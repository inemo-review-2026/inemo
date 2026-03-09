import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, LayerNorm, Linear, ReLU, Sequential, TransformerEncoder, TransformerEncoderLayer

#from layers.fc import MLP
#from layers.layer_norm import LayerNorm

# ------------------------
# ---- Self Attention ----
# ------------------------
numfeats1 = 34#16# number of features see the main
numfeats2 = 2#8
numfeats3 = 8
emsize = 768

timedim1 = 7840#1239
timedim2 = 128514#103 #102
timedim3 = 128
nhead=12
num_layers=8

dropout_r = 0.1
ans_size = 2
ff_size=2048

# ---------------------------
# ---- Feed Forward Nets ----
# ---------------------------

class FFN(nn.Module):
    def __init__(self):
        super(FFN, self).__init__()

        self.mlp = MLP(
            in_size=emsize,
            mid_size=ff_size,
            out_size=emsize,
            dropout_r=dropout_r,
            use_relu=True
        )

    def forward(self, x):
        return self.mlp(x)
    
    # ------------------------------
# ---- Multi-Head Attention ----
# ------------------------------

class MHAtt(nn.Module):
    def __init__(self):
        super(MHAtt, self).__init__()


        self.linear_v = nn.Linear(emsize, emsize)
        self.linear_k = nn.Linear(emsize, emsize)
        self.linear_q = nn.Linear(emsize, emsize)
        self.linear_merge = nn.Linear(emsize, emsize)

        self.dropout = nn.Dropout(dropout_r)

    def forward(self, v, k, q, mask):
        n_batches = q.size(0)
        v = self.linear_v(v).view(
            n_batches,
            -1,
            nhead,
            int(emsize / nhead)
        ).transpose(1, 2)

        k = self.linear_k(k).view(
            n_batches,
            -1,
            nhead,
            int(emsize / nhead)
        ).transpose(1, 2)

        q = self.linear_q(q).view(
            n_batches,
            -1,
            nhead,
            int(emsize / nhead)
        ).transpose(1, 2)

        atted = self.att(v, k, q, mask)

        atted = atted.transpose(1, 2).contiguous().view(
            n_batches,
            -1,
            emsize
        )
        atted = self.linear_merge(atted)

        return atted

    def att(self, value, key, query, mask):
        d_k = query.size(-1)

        scores = torch.matmul(
            query, key.transpose(-2, -1)
        ) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)

        att_map = F.softmax(scores, dim=-1)
        att_map = self.dropout(att_map)

        return torch.matmul(att_map, value)
    
class MLP(nn.Module):
    def __init__(self, in_size, mid_size, out_size, dropout_r=0., use_relu=True):
        super(MLP, self).__init__()

        self.fc = FC(in_size, mid_size, dropout_r=dropout_r, use_relu=use_relu)
        self.linear = nn.Linear(mid_size, out_size)

    def forward(self, x):
        return self.linear(self.fc(x))


class FC(nn.Module):
    def __init__(self, in_size, out_size, dropout_r=0., use_relu=True):
        super(FC, self).__init__()
        self.dropout_r = dropout_r
        self.use_relu = use_relu

        self.linear = nn.Linear(in_size, out_size)

        if use_relu:
            self.relu = nn.ReLU(inplace=True)

        if dropout_r > 0:
            self.dropout = nn.Dropout(dropout_r)

    def forward(self, x):
        x = self.linear(x)

        if self.use_relu:
            x = self.relu(x)

        if self.dropout_r > 0:
            x = self.dropout(x)

        return x
    
# ------------------------------
# ---------- Flattening --------
# ------------------------------

class AttFlat(nn.Module):
    def __init__(self, flat_glimpse, merge=False):
        super(AttFlat, self).__init__()

        self.merge = merge
        self.flat_glimpse = flat_glimpse
        self.mlp = MLP(
            in_size=emsize,
            mid_size=ff_size,
            out_size=flat_glimpse,
            dropout_r=dropout_r,
            use_relu=True
        )

        if self.merge:
            self.linear_merge = nn.Linear(
                emsize * flat_glimpse,
                emsize * 2
            )

    def forward(self, x, x_mask):
        att = self.mlp(x)
        if x_mask is not None:
            att = att.masked_fill(
                x_mask.squeeze(1).squeeze(1).unsqueeze(2),
                -1e9
            )
        att = F.softmax(att, dim=1)

        att_list = []
        for i in range(self.flat_glimpse):
            att_list.append(
                torch.sum(att[:, :, i: i + 1] * x, dim=1)
            )

        if self.merge:
            x_atted = torch.cat(att_list, dim=1)
            x_atted = self.linear_merge(x_atted)

            return x_atted

        return torch.stack(att_list).transpose_(0, 1)
    
# ------------------------
# ---- Self Attention ----
# ------------------------

class SA(nn.Module):
    def __init__(self):
        super(SA, self).__init__()

        self.mhatt = MHAtt()
        self.ffn = FFN()

        self.dropout1 = nn.Dropout(dropout_r)
        self.norm1 = LayerNorm(emsize)

        self.dropout2 = nn.Dropout(dropout_r)
        self.norm2 = LayerNorm(emsize)

    def forward(self, y, y_mask):
        y = self.norm1(y + self.dropout1(
            self.mhatt(y, y, y, y_mask)
        ))

        y = self.norm2(y + self.dropout2(
            self.ffn(y)
        ))

        return y
    
# -------------------------------
# ---- Self Guided Attention ----
# -------------------------------

class SGA(nn.Module):
    def __init__(self):
        super(SGA, self).__init__()

        self.mhatt1 = MHAtt()
        self.mhatt2 = MHAtt()
        self.ffn = FFN()

        self.dropout1 = nn.Dropout(dropout_r)
        self.norm1 = LayerNorm(emsize)

        self.dropout2 = nn.Dropout(dropout_r)
        self.norm2 = LayerNorm(emsize)

        self.dropout3 = nn.Dropout(dropout_r)
        self.norm3 = LayerNorm(emsize)

    def forward(self, x, y, x_mask, y_mask):
        x = self.norm1(x + self.dropout1(
            self.mhatt1(v=x, k=x, q=x, mask=x_mask)
        ))

        x = self.norm2(x + self.dropout2(
            self.mhatt2(v=y, k=y, q=x, mask=y_mask)
        ))

        x = self.norm3(x + self.dropout3(
            self.ffn(x)
        ))

        return x


def make_mask(feature):
    return (torch.sum(
        torch.abs(feature),
        dim=-1
    ) == 0).unsqueeze(1).unsqueeze(2)


class Block(nn.Module):
    def __init__(self, i):
        super(Block, self).__init__()

        self.sa1 = SA()
        self.sa2 = SGA()
        self.sa3 = SGA()

        self.last = (i == num_layers-1)
        if not self.last:
            self.att_lang = AttFlat(timedim3, merge=False)
            self.att_audio = AttFlat(timedim3, merge=False)
            self.att_vid = AttFlat(timedim3, merge=False)
            self.norm_l = LayerNorm(emsize)
            self.norm_a = LayerNorm(emsize)
            self.norm_v = LayerNorm(emsize)
            self.dropout = nn.Dropout(dropout_r)

    def forward(self, x, x_mask, y, y_mask, z, z_mask):

        ax = self.sa1(x, x_mask)
        ay = self.sa2(y, x, y_mask, x_mask)
        az = self.sa3(z, x, z_mask, x_mask)

        x = ax + x
        y = ay + y
        z = az + z

        if self.last:
            return x, y, z

        ax = self.att_lang(x, x_mask)
        ay = self.att_audio(y, y_mask)
        az = self.att_vid(z, y_mask)

        return self.norm_l(x + self.dropout(ax)), \
               self.norm_a(y + self.dropout(ay)), \
               self.norm_v(z + self.dropout(az))
    
'''class Model_LAV(nn.Module):
    def __init__(self):
        super(Model_LAV, self).__init__()

        self.linear_changedimt1 = nn.Linear(timedim1, timedim3)
        self.linear_changedimt2 = nn.Linear(timedim2, timedim3)

        # Feature size to hid size
        self.adapterx = nn.Linear(numfeats1, emsize)
        self.adaptery = nn.Linear(numfeats2, emsize)
        self.adapterz= nn.Linear(numfeats3, emsize)
        # Encoder blocks
        self.enc_list = nn.ModuleList([Block(i) for i in range(num_layers)])

        # Flattenting features before proj
        self.attflat_ac   = AttFlat(1, merge=True)
        self.attflat_vid  = AttFlat(1, merge=True)
        self.attflat_lang = AttFlat(1, merge=True)

        # Classification layers
        self.proj_norm = LayerNorm(2 * emsize)
        self.proj = self.proj = nn.Linear(2 * emsize, ans_size)
        
    def forward(self, x, y):

        x = self.linear_changedimt1(x.transpose(1, 2)).transpose(1, 2)
        # print('x shape', x.shape)
        z = y
        y = self.linear_changedimt2(y.transpose(1, 2)).transpose(1, 2)
        z = self.linear_changedimt2(z.transpose(1, 2)).transpose(1, 2)

        # print(f"after z and z dimanesion is {z.shape}")
        x_mask = make_mask(x)
        y_mask = make_mask(y)
        z_mask = make_mask(z)
        # print(f"after MASK Z and z dimanesion is {z.shape}")
        x = self.adapterx(x)
        y, z = self.adaptery(y), self.adapterz(z)


        for i, dec in enumerate(self.enc_list):
            x_m, y_m, z_m = None, None, None
            if i == 0:
                x_m, y_m, z_m = x_mask, y_mask, z_mask
            x, y, z = dec(x, x_m, y, y_m, z, z_m)


        x = self.attflat_lang(
            x,
            None
        )

        y = self.attflat_ac(
            y,
            None
        )

        z = self.attflat_ac(
            z,
            None
        )


        # Classification layers
        proj_feat = x + y + z
        proj_feat = self.proj_norm(proj_feat)
        ans = self.proj(proj_feat)

        return ans
        self.sa3 = SGA()

        self.last = (i == num_layers-1)
        if not self.last:
            self.att_lang = AttFlat(timedim3, merge=False)
            self.att_audio = AttFlat(timedim3, merge=False)
            self.att_vid = AttFlat(timedim3, merge=False)
            self.norm_l = LayerNorm(emsize)
            self.norm_a = LayerNorm(emsize)
            self.norm_v = LayerNorm(emsize)
            self.dropout = nn.Dropout(dropout_r)

    def forward(self, x, x_mask, y, y_mask, z, z_mask):

        ax = self.sa1(x, x_mask)
        ay = self.sa2(y, x, y_mask, x_mask)
        az = self.sa3(z, x, z_mask, x_mask)

        x = ax + x
        y = ay + y
        z = az + z

        if self.last:
            return x, y, z

        ax = self.att_lang(x, x_mask)
        ay = self.att_audio(y, y_mask)
        az = self.att_vid(z, y_mask)

        return self.norm_l(x + self.dropout(ax)), \
               self.norm_a(y + self.dropout(ay)), \
               self.norm_v(z + self.dropout(az))'''
    
class Model_LAV(nn.Module):
    def __init__(self):
        super(Model_LAV, self).__init__()

        self.linear_changedimt1 = nn.Linear(timedim1, timedim3)
        self.linear_changedimt2 = nn.Linear(timedim2, timedim3)

        # Feature size to hid size
        self.adapterx = nn.Linear(numfeats1, emsize)
        self.adaptery = nn.Linear(numfeats2, emsize)
        #self.adapterz= nn.Linear(numfeats3, emsize)
        # Encoder blocks
        self.enc_list = nn.ModuleList([Block(i) for i in range(num_layers)])

        # Flattenting features before proj
        self.attflat_ac   = AttFlat(1, merge=True)
        self.attflat_vid  = AttFlat(1, merge=True)
        self.attflat_lang = AttFlat(1, merge=True)

        # Classification layers
        self.proj_norm = LayerNorm(2 * emsize)
        self.proj = self.proj = nn.Linear(2 * emsize, ans_size)


    def forward(self, x, y):
        z = y
        x = self.linear_changedimt1(x.transpose(1, 2)).transpose(1, 2)
        # print('x shape', x.shape)

        y = self.linear_changedimt2(y.transpose(1, 2)).transpose(1, 2)
        z = self.linear_changedimt2(z.transpose(1, 2)).transpose(1, 2)

        # print(f"after z and z dimanesion is {z.shape}")
        x_mask = make_mask(x)
        y_mask = make_mask(y)
        z_mask = make_mask(z)
        # print(f"after MASK Z and z dimanesion is {z.shape}")
        x = self.adapterx(x)
        y, z = self.adaptery(y), self.adaptery(z)


        for i, dec in enumerate(self.enc_list):
            x_m, y_m, z_m = None, None, None
            if i == 0:
                x_m, y_m, z_m = x_mask, y_mask, z_mask
            x, y, z = dec(x, x_m, y, y_m, z, z_m)


        x = self.attflat_lang(
            x,
            None
        )

        y = self.attflat_ac(
            y,
            None
        )

        z = self.attflat_ac(
            z,
            None
        )


        # Classification layers
        proj_feat = x + y + z
        proj_feat = self.proj_norm(proj_feat)
        ans = self.proj(proj_feat)

        return ans