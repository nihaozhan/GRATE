import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
# from torch_geometric.nn import ResGatedGraphConv
from GatedGCNConv import GatedGCNConv

class GCN(nn.Module):
    def __init__(self, embedding_dim):
        super(GCN, self).__init__()
        # self.gcn = ResGatedGraphConv(in_channels=embedding_dim, out_channels=embedding_dim)
        self.gcn = GatedGCNConv(in_dim=embedding_dim, out_dim=embedding_dim)
        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)
        
    def forward(self, node_input, edge_mask=None):
        batch_size, n_node, _ = node_input.size()
        if edge_mask is None:
            raise ValueError("GCN edge mask cannot be None")

        data_list = []
        for i in range(batch_size):
            x = node_input[i]  # [n_node, node_dim]
            mask = edge_mask[i]  # [n_node, n_node]
            edge_index = (mask == 0).nonzero(as_tuple=False).t().contiguous().long()
            data = Data(x=x, edge_index=edge_index)
            data_list.append(data)

        batch = Batch.from_data_list(data_list)
        out = self.gcn(batch.x, batch.edge_index)  # [total_num_nodes, node_dim]
        out_list = out.split(n_node, dim=0)  # list of [n_node, node_dim]
        out = torch.stack(out_list, dim=0)   # [batch_size, n_node, node_dim]

        return out

# a pointer network layer for policy output
class SingleHeadAttention(nn.Module):
    def __init__(self, embedding_dim):
        super(SingleHeadAttention, self).__init__()
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = embedding_dim
        self.key_dim = self.value_dim
        self.tanh_clipping = 10
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(self.input_dim, self.key_dim))

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, k, mask=None):
        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)

        k_flat = k.reshape(-1, n_dim)
        q_flat = q.reshape(-1, n_dim)
        shape_k = (n_batch, n_key, -1)
        shape_q = (n_batch, n_query, -1)

        Q = torch.matmul(q_flat, self.w_query).view(shape_q)
        K = torch.matmul(k_flat, self.w_key).view(shape_k)

        U = self.norm_factor * torch.matmul(Q, K.transpose(1, 2)) 
        U = self.tanh_clipping * torch.tanh(U)

        if mask is not None:
            U = U.masked_fill(mask == 1, -1e8)
        attention = torch.log_softmax(U, dim=-1)

        return attention

# standard multi head attention layer
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, n_heads):
        super(MultiHeadAttention, self).__init__()
        self.n_heads = n_heads
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = self.embedding_dim // self.n_heads
        self.key_dim = self.value_dim
        self.query_dim = self.value_dim
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.query_dim))
        self.w_key = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.key_dim))
        self.w_value = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.value_dim))
        self.w_out = nn.Parameter(torch.Tensor(self.n_heads, self.value_dim, self.embedding_dim))

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, k=None, v=None, key_padding_mask=None, edge_mask=None):
        if k is None:
            k = q
        if v is None:
            v = q

        n_batch, n_key, n_dim = k.size() 
        n_query = q.size(1)
        n_value = v.size(1)
        k_flat = k.contiguous().view(-1, n_dim)
        v_flat = v.contiguous().view(-1, n_dim)
        q_flat = q.contiguous().view(-1, n_dim)
        shape_v = (self.n_heads, n_batch, n_value, -1)
        shape_k = (self.n_heads, n_batch, n_key, -1)
        shape_q = (self.n_heads, n_batch, n_query, -1)

        Q = torch.matmul(q_flat, self.w_query).view(shape_q)  
        K = torch.matmul(k_flat, self.w_key).view(shape_k)  
        V = torch.matmul(v_flat, self.w_value).view(shape_v)  

        U = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))  

        if edge_mask is not None:
            edge_mask = edge_mask.view(1, n_batch, n_query, n_key).expand_as(U)

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.repeat(1, n_query, 1)
            key_padding_mask = key_padding_mask.view(1, n_batch, n_query, n_key).expand_as(U) 

        if edge_mask is not None and key_padding_mask is not None:
            mask = (edge_mask + key_padding_mask)
        elif edge_mask is not None:
            mask = edge_mask
        elif key_padding_mask is not None:
            mask = key_padding_mask
        else:
            mask = None

        if mask is not None:
            U = U.masked_fill(mask > 0, -1e8)

        attention = torch.softmax(U, dim=-1)  
        heads = torch.matmul(attention, V)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).reshape(-1, self.n_heads * self.value_dim),
            # [batch_size*n_query, n_heads*value_dim]
            self.w_out.view(-1, self.embedding_dim)
            # [n_heads*value_dim, embedding_dim]
        ).view(-1, n_query, self.embedding_dim)

        return out, attention

class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim, n_heads, gnn_layers, attn_layers,
                 alpha, gnn_dropout, attn_dropout, gnn_weight):
        super(EncoderLayer, self).__init__()
        self.gnn_ln = nn.ModuleList()
        self.gnn = nn.ModuleList()
        self.gnn_fc_ln = nn.ModuleList()
        self.gnn_fc = nn.ModuleList()
        for _ in range(gnn_layers):
            self.gnn_ln.append(nn.LayerNorm(embedding_dim))
            self.gnn.append(GCN(embedding_dim))
            self.gnn_fc_ln.append(nn.LayerNorm(embedding_dim))
            self.gnn_fc.append(nn.Sequential(nn.Linear(embedding_dim, 512), 
                                             nn.ReLU(inplace=True), 
                                             nn.Linear(512, embedding_dim)))
        
        self.attn_ln = nn.ModuleList()
        self.attn = nn.ModuleList()
        self.attn_fc_ln = nn.ModuleList()
        self.attn_fc = nn.ModuleList()
        for _ in range(attn_layers):
            self.attn_ln.append(nn.LayerNorm(embedding_dim))
            self.attn.append(MultiHeadAttention(embedding_dim, n_heads))
            self.attn_fc_ln.append(nn.LayerNorm(embedding_dim))
            self.attn_fc.append(nn.Sequential(nn.Linear(embedding_dim, 512), 
                                              nn.ReLU(inplace=True), 
                                              nn.Linear(512, embedding_dim)))
            
        # self.fc = nn.Linear(2*embedding_dim, embedding_dim)
        
        self.fc = nn.Sequential(nn.Linear(embedding_dim, 512), 
                                nn.ReLU(inplace=True), 
                                nn.Linear(512, embedding_dim))

        self.gnn_layers = gnn_layers
        self.attn_layers = attn_layers
        self.alpha = alpha
        self.gnn_dropout = gnn_dropout
        self.attn_dropout = attn_dropout
        self.gnn_weight = gnn_weight

    def forward(self, src, key_padding_mask=None, edge_mask=None):
        layer_1 = []
        layer_2 = []
        layer_3 = []
        layer_4 = []
        layer_5 = []
        h1 = src
        h2 = src
        for i in range(self.gnn_layers):
            layer_1.append(h1)
            h1 = self.gnn_ln[i](h1)
            # local MPNN
            h1= self.gnn[i](node_input=h1, edge_mask=edge_mask)
            h1 = self.alpha * h1 + (1-self.alpha) * layer_1[i]
            h1 = F.dropout(h1, p=self.gnn_dropout, training=self.training)
            layer_2.append(h1)
            h1 = self.gnn_fc_ln[i](h1)
            h1 = self.gnn_fc[i](h1)
            h1 = self.alpha * h1 + (1-self.alpha) * layer_2[i]
            h1 = F.dropout(h1, p=self.gnn_dropout, training=self.training)

        for j in range(self.attn_layers):
            layer_3.append(h2)
            h2 = self.attn_ln[j](h2)
            # global attention
            h2, _ = self.attn[j](q=h2, key_padding_mask=key_padding_mask)
            h2 = self.alpha * h2 + (1-self.alpha) * layer_3[j]
            h2 = F.dropout(h2, p=self.attn_dropout, training=self.training)
            layer_4.append(h2)
            h2 = self.attn_fc_ln[j](h2)
            h2 = self.attn_fc[j](h2)
            h2 = self.alpha * h2 + (1-self.alpha) * layer_4[j]
            h2 = F.dropout(h2, p=self.attn_dropout, training=self.training)

        # h = torch.cat((h1, h2), dim=-1)
        # h = self.fc(h)

        h = self.gnn_weight * h1 + (1-self.gnn_weight) * h2
        layer_5.append(h)
        h = self.fc(h)
        h = self.alpha * h + (1-self.alpha) * layer_5[0]

        return h
    
class DecoderLayer(nn.Module):
    def __init__(self, embedding_dim, n_heads, alpha, attn_dropout):
        super(DecoderLayer, self).__init__()
        self.attn_ln = nn.LayerNorm(embedding_dim)
        self.attn = MultiHeadAttention(embedding_dim, n_heads)
        self.attn_fc_ln = nn.LayerNorm(embedding_dim)
        self.attn_fc = nn.Sequential(nn.Linear(embedding_dim, 512), 
                                     nn.ReLU(inplace=True), 
                                     nn.Linear(512, embedding_dim))
        self.alpha = alpha
        self.attn_dropout = attn_dropout

    def forward(self, tgt, memory, key_padding_mask=None, edge_mask=None):
        layer_1 = []
        layer_2 = []
        layer_1.append(tgt)
        tgt = self.attn_ln(tgt)
        memory = self.attn_ln(memory)
        h, w = self.attn(q=tgt, k=memory, v=memory, key_padding_mask=key_padding_mask, 
                          edge_mask=edge_mask)
        h = self.alpha * h + (1-self.alpha) * layer_1[0]
        h = F.dropout(h, p=self.attn_dropout, training=self.training)
        layer_2.append(h)
        h = self.attn_fc_ln(h)
        h = self.attn_fc(h)
        h = self.alpha * h + (1-self.alpha) * layer_2[0]
        h = F.dropout(h, p=self.attn_dropout, training=self.training)

        return h, w
    
class Encoder(nn.Module):
    def __init__(self, node_dim=4, embedding_dim=128, n_heads=8, n_layers=3, gnn_layers=2, 
                 attn_layers=1, alpha=0.5, gnn_dropout=0, attn_dropout=0, gnn_weight=0.8):
        super(Encoder, self).__init__()
        self.initial_embedding = nn.Linear(node_dim, embedding_dim)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(EncoderLayer(embedding_dim=embedding_dim, n_heads=n_heads, 
                                            gnn_layers=gnn_layers, attn_layers=attn_layers, 
                                            alpha=alpha, gnn_dropout=gnn_dropout, 
                                            attn_dropout=attn_dropout, gnn_weight=gnn_weight))

    def forward(self, src, key_padding_mask=None, edge_mask=None):
        h = self.initial_embedding(src)
        for layer in self.layers:
            h = layer(h, key_padding_mask=key_padding_mask, edge_mask=edge_mask)
        return h
    
class Decoder(nn.Module):
    def __init__(self, embedding_dim=128, n_heads=8, n_layers=1, alpha=0.5, attn_dropout=0):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(DecoderLayer(embedding_dim=embedding_dim, n_heads=n_heads, 
                                            alpha=alpha, attn_dropout=attn_dropout))

    def forward(self, tgt, memory, key_padding_mask=None, edge_mask=None):
        for layer in self.layers:
            tgt, w = layer(tgt, memory, key_padding_mask=key_padding_mask, edge_mask=edge_mask)
        return tgt, w

class PolicyNet(nn.Module):
    def __init__(self, node_dim, embedding_dim):
        super(PolicyNet, self).__init__()
        # graph encoder
        self.encoder = Encoder(node_dim=node_dim, embedding_dim=embedding_dim)
        # decoder
        self.decoder = Decoder(embedding_dim=embedding_dim)
        self.current_embedding = nn.Linear(embedding_dim * 2, embedding_dim)
        # pointer
        self.pointer = SingleHeadAttention(embedding_dim)

    def encode_graph(self, node_inputs, node_padding_mask, edge_mask):
        enhanced_node_feature = self.encoder(src=node_inputs, 
                                             key_padding_mask=node_padding_mask, 
                                             edge_mask=edge_mask) #[1,N,128]
        return enhanced_node_feature
    
    def decode_state(self, enhanced_node_feature, current_index, node_padding_mask):
        embedding_dim = enhanced_node_feature.size()[2]
        current_node_feature = torch.gather(enhanced_node_feature, 1, 
                                            current_index.repeat(1, 1, embedding_dim))
        enhanced_current_node_feature, _ = self.decoder(current_node_feature,
                                                        enhanced_node_feature,
                                                        node_padding_mask)
        return current_node_feature, enhanced_current_node_feature

    def output_policy(self, current_node_feature, enhanced_current_node_feature,
                      enhanced_node_feature, current_edge, edge_padding_mask):
        embedding_dim = enhanced_node_feature.size()[2]
        current_state_feature = self.current_embedding(torch.cat((enhanced_current_node_feature, 
                                                                  current_node_feature), dim=-1))
        neighboring_feature = torch.gather(enhanced_node_feature, 1,
                                           current_edge.repeat(1, 1, embedding_dim))
        logp = self.pointer(current_state_feature, neighboring_feature, edge_padding_mask)
        logp = logp.squeeze(1)
        return logp

    # @torch.compile
    def forward(self, node_inputs, node_padding_mask, edge_mask, current_index,
                current_edge, edge_padding_mask):
        enhanced_node_feature = self.encode_graph(node_inputs, node_padding_mask, edge_mask)
        current_node_feature, enhanced_current_node_feature = self.decode_state(
            enhanced_node_feature, current_index, node_padding_mask)
        logp = self.output_policy(current_node_feature, enhanced_current_node_feature,
                                  enhanced_node_feature, current_edge, edge_padding_mask)
        return logp

class QNet(nn.Module):
    def __init__(self, node_dim, embedding_dim):
        super(QNet, self).__init__()
        # graph encoder
        self.encoder = Encoder(node_dim=node_dim, embedding_dim=embedding_dim)
        # decoder
        self.decoder = Decoder(embedding_dim=embedding_dim)
        self.q_values_layer = nn.Linear(embedding_dim * 3, 1)

    def encode_graph(self, node_inputs, node_padding_mask, edge_mask):
        enhanced_node_feature = self.encoder(src=node_inputs, 
                                             key_padding_mask=node_padding_mask, 
                                             edge_mask=edge_mask)
        return enhanced_node_feature

    def decode_state(self, enhanced_node_feature, current_index, node_padding_mask):
        embedding_dim = enhanced_node_feature.size()[2]
        current_node_feature = torch.gather(enhanced_node_feature, 1, 
                                            current_index.repeat(1, 1, embedding_dim))
        enhanced_current_node_feature, _ = self.decoder(current_node_feature,
                                                        enhanced_node_feature,
                                                        node_padding_mask)
        return current_node_feature, enhanced_current_node_feature

    def output_q(self, current_node_feature, enhanced_current_node_feature, enhanced_node_feature,
                 current_edge, edge_padding_mask):
        embedding_dim = enhanced_node_feature.size()[2]
        k_size = current_edge.size()[1]
        current_state_feature = torch.cat((enhanced_current_node_feature, 
                                           current_node_feature), dim=-1)
        neighboring_feature = torch.gather(enhanced_node_feature, 1, 
                                           current_edge.repeat(1, 1, embedding_dim))
        action_features = torch.cat((current_state_feature.repeat(1, k_size, 1), 
                                     neighboring_feature), dim=-1)
        q_values = self.q_values_layer(action_features)
        return q_values

    def forward(self, node_inputs, node_padding_mask, edge_mask, current_index,
                current_edge, edge_padding_mask):
        enhanced_node_feature = self.encode_graph(node_inputs, node_padding_mask, edge_mask)
        current_node_feature, enhanced_current_node_feature = self.decode_state(
            enhanced_node_feature, current_index, node_padding_mask)
        q_values = self.output_q(current_node_feature, enhanced_current_node_feature,
                                 enhanced_node_feature, current_edge, edge_padding_mask)
        return q_values