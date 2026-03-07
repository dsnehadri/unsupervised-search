import torch
import torch.nn as nn
from torch.quantization import FakeQuantize, MovingAverageMinMaxObserver
import numpy as np
from model_blocks import pairwise, x_to_p4, ms_from_p4s, get_mse

#%%%%%%% Helper Functions %%%%%%%%#

# creates a FakeQuantize module for a given bit-width

def make_fq(bits):
    if bits is None:
        return nn.identity()

    qmin = -(2**(bits-1) -1)
    qmax = 2**(bits-1) -1

    return FakeQuantize(
        observer=MovingAverageMinMaxObserver,
        quant_min = qmin,
        quant_max = qmax,
        dtype=torch.qint8 if bits <= 8 else torch.qint32,
    )

#%%%%%%% Classes %%%%%%%%#

class QuantizedDNN_block(nn.Module):

    def __init__(self, original_block, bits=8):


        super().__init__()
        self.input_bn = original_block.input_bn
        self.net = original_block.net

        self.fq_acts = nn.ModuleList()
        self.fq_weights = nn.ModuleList()
        
        for module in self.net:
            if isinstance(module, nn.Linear):
                self.fq_acts.append(make_fq(bits))
                self.fq_weights.append(make_fq(bits))

    def forward(self, x):
        if self.input_bn is not None:
            x = self.input_bn(x.transpose(1,2)) # must transpose because batchnorm expects N,C,L rather than N,L,C like multihead
            x = x.transpose(1,2) # revert transpose

        linear_idx = 0 
        for module in self.net:
            if isinstance(module, nn.Linear):
                # get qunatized weights
                w = self.fq_weights[linear_idx](module.weight)
                # do linear op
                x = nn.functional.linear(x, w, module.bias)
                # quantize activation output
                x = self.fq_acts[linear_idx](x)
                linear_idx += 1
            else:
                #its either a layer norm or relu, pass through
                x = module(x)
        return x

class QuantizedAttnBlock(nn.Module):

    def __init__(self, original_block, bits = 8):
        super().__init__()
        
        # multihead attention
        self.attn = original_block.attn
        self.post_attn_norm = original_block.post_attn_norm
        self.ffwd = original_block.ffwd
        self.post_ffwd_norm = original_block.post_ffwd_norm

        self.fq_attn_out = make_fq(bits)

        self.fq_ffwd_acts = nn.ModuleList()
        self.fq_ffwd_weights = nn.ModuleList()
        for module in self.ffwd:
            if isinstance(module, nn.Linear):
                self.fq_ffwd_acts.append(make_fq(bits))
                self.fq_ffwd_weights.append(make_fq(bits))      

    def forward(self, Q, K, V, key_padding_mask, attn_mask):
        ''' 
        Input is (Batch, Jet, Embedding Dim) = (B,J,E) 
        Output is (B,J,E)
        '''

        residual = V
        
        # attention
        V, _ = self.attn(query=Q, key=K, value=V, key_padding_mask=key_padding_mask, attn_mask = attn_mask, need_weights=False)

        V = self.fq_attn_out(V)

        # skip connection & norm
        if V.shape == residual.shape:
            V = V + residual
        V = self.post_attn_norm(V)

        # feed forward & skip connection & norm
        residual = V
        linear_idx = 0
        for module in self.ffwd:
            if isinstance(module, nn.Linear):
                w = self.fq_ffwd_weights[linear_idx](module.weight)
                V = nn.functional.linear(V, w, module.bias)
                V = self.fq_ffwd_acts[linear_idx](V)
                linear_idx += 1
            else:
                V = module(V)

        V = V + residual
        V = self.post_ffwd_norm(V)

        return V

class Encoder(nn.Module):

    def __init__(self, embed_input_dim, embed_nlayers, embed_dim, mlp_input_dim, mlp_nlayers, mlp_dim, attn_blocks_n, attn_block_num_heads, attn_block_ffwd_on, attn_block_ffwd_nlayers, attn_block_ffwd_dim, gumbel_softmax_config, out_dim, doWij, ae_dim, ae_depth, do_gumbel, mass_scale):

        super().__init__()

        # number of target (T) objects (g1,g2,ISR)
        self.T = out_dim

        # embed, In -> Out : J,C -> J,E
        self.embed = DNN_block([embed_input_dim] + (embed_nlayers+1)*[embed_dim], normalize_input=True)

        # position encoding based on (eta,cos(phi),sin(phi))
        self.doWij = doWij
        if self.doWij:
            # MLP for Wij
            mlp_dimensions = [mlp_input_dim] + mlp_nlayers*[mlp_dim] + [1]
            self.mlp = DNN_block(mlp_dimensions, normalize_input=False)

        # object attention blocks, In -> Out : J,E -> J,E
        ffwd_dims = [[attn_block_ffwd_dim]*attn_block_ffwd_nlayers + [embed_dim]] * attn_blocks_n
        self.obj_blocks = nn.ModuleList([AttnBlock(embed_dim=embed_dim, num_heads=attn_block_num_heads, ffwd_dims=ffwd_dims[cfg]) for cfg in range(attn_blocks_n)])
        
        # candidate attention blocks, In -> Out : T,E -> T,E
        self.gumbel_softmax_config = gumbel_softmax_config
        self.cand_blocks = nn.ModuleList([AttnBlock(embed_dim=embed_dim, num_heads=attn_block_num_heads, ffwd_dims=ffwd_dims[cfg]) for cfg in range(attn_blocks_n)])
        
        # cross attention blocks, In -> Out : J,E -> J,E
        self.cross_blocks = nn.ModuleList([AttnBlock(embed_dim=embed_dim, num_heads=attn_block_num_heads, ffwd_dims=ffwd_dims[cfg]) for cfg in range(attn_blocks_n)])

        # build candidates from T scores: J,E -> T,E
        
        # autoencoder blocks E-T+1 -> B -> E-T+1
        # drops the T jet scores from the features and adds the mass
        self.ae_in = DNN_block(cascade_dims(embed_dim-self.T+1, ae_dim, ae_depth), normalize_input=False)
        self.ae_out = DNN_block(cascade_dims(ae_dim, embed_dim-self.T+1, ae_depth), normalize_input=False)

        self.do_gumbel = do_gumbel
        self.mass_scale = mass_scale

    def forward(self, x, w, mask, loss=None):

        # embed and remask, In -> Out : J,C -> J,E
        originalx = x
        x = self.embed(x)
        x = x.masked_fill(mask.unsqueeze(-1).repeat(1,1,x.shape[-1]).bool(), 0)

        # attention mechanism
        for ib in range(len(self.obj_blocks)):

            # pairwise + MLP
            if self.doWij:
                if ib == 0:
                    wij = pairwise(w)
                    wij = self.mlp(wij)
                    wij = wij.squeeze(-1)
                    wij = wij.repeat(self.obj_blocks[ib].attn.num_heads,1,1)
            else:
                wij = None


            # apply attention and remask, In -> Out : J,C -> J,E
            x = self.obj_blocks[ib](Q=x, K=x, V=x, key_padding_mask=mask.bool(), attn_mask=wij)
            x = x.masked_fill(mask.unsqueeze(-1).repeat(1,1,x.shape[-1]).bool(), 0)

            # candidate attention
            jet_choice  = self.get_jet_choice(x)
            c = torch.bmm(jet_choice.transpose(2,1), x) # (T,J)x (J,E) -> T,E
            c = self.cand_blocks[ib](Q=c, K=c, V=c, key_padding_mask=None, attn_mask=None) # T,E

            # cross attention, In -> Out : (J,E)x(E,T)x(T,E) -> J,E
            x = self.cross_blocks[ib](Q=x, K=c, V=c, key_padding_mask=None, attn_mask=None) # J,E
            x = x.masked_fill(mask.unsqueeze(-1).repeat(1,1,x.shape[-1]).bool(), 0)
            
        #build candidate mass from original jet 4-vector
        jp4 = x_to_p4(originalx)
        jet_choice  = self.get_jet_choice(x)
        candidates_p4 = torch.bmm(jet_choice.transpose(2,1), jp4)
        cmass = ms_from_p4s(candidates_p4)/self.mass_scale #arbitrary scaling factor

        c       = torch.cat([c[:,:,self.T:],cmass[:,:,None]],-1) #drop the category scores, add the mass

        #autoencoders
        c0        = c[:,0]
        c0_latent = self.ae_in(c0)
        c0_out    = self.ae_out(c0_latent)

        c1        = c[:,1]
        c1_latent = self.ae_in(c1)
        c1_out    = self.ae_out(c1_latent)

        loss  = get_mse(c0, c0_out) + get_mse(c1, c1_out)
        xloss = get_mse(c0, c1_out) + get_mse(c1, c0_out)

        return loss, xloss, candidates_p4, jet_choice

    def get_jet_choice(self,x):
        if self.T==3:
            # after initialization the jet scores for the 3 categories are similar and
            # often it collapses to predict everything ISR. By shifting before the softmax
            # it starts predicting jets in BSM candidates, and later adjusts ISR predictions
            x[:,:,2] -= 1

        if self.training:
            # differential but relies on probability distribution
            if self.do_gumbel:
                jet_choice = nn.functional.gumbel_softmax(x[:,:,:self.T], dim=2, **self.gumbel_softmax_config) # J, T
            else:
                # divide by some temperature to make the preditions almost one-hot
                jet_choice = nn.functional.softmax(x[:,:,:self.T]/0.1, dim=2) # J, T
        else:
            # not differential but justs max per row
            jet_choice = nn.functional.one_hot(torch.argmax(x[:,:,:self.T],dim=-1), num_classes=self.T).float() # J, T
        return jet_choice

def x_to_p4(x):
    pt = torch.exp(x[..., 0])
    pt[pt==1] = 0 #padded log(pt) had been set -inf->0
    eta = x[..., 1]
    px = pt*x[..., 2]
    py = pt*x[..., 3]
    e = torch.exp(x[..., 4])
    e[e==1] = 0 #padded log(e) had been set -inf->0
    pz = pt * torch.sinh(eta)

    return torch.stack([e,px,py,pz], -1)
    
def m2s_from_p4s(p4s, eps=1e-4):
    #add some tiny energy to prevent negative masses from rounding errors
    m2s = (p4s[...,0]*(1+eps))**2 - p4s[...,1]**2 - p4s[...,2]**2 - p4s[...,3]**2+eps
    return m2s

def ms_from_p4s(p4s, eps=1e-4):
    m2s = m2s_from_p4s(p4s, eps=eps)
    return torch.sqrt(m2s)

def cascade_dims(input_dim, output_dim, depth):
    dimensions = [int(output_dim + (input_dim - output_dim)*(depth-i)/depth) for i in range(depth+1)]
    return dimensions

def get_mse(xin, xout):
    return torch.mean((xin-xout)**2, -1)
