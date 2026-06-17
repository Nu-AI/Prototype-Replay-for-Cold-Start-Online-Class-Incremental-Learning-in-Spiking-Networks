# -----------------------------------------------------------------------------
# This file is derived from the DECOLLE public repository.
#
# Modifications:
# Modified by: Fatima Tuz Zohora
# Modification dates: 2025-2026
#
# Modified for the code accompanying:
# Fatima Tuz Zohora and Dhireesha Kudithipudi,
# "Prototype Replay for Cold-Start Online Class-Incremental Learning in Spiking Networks",
# ACM International Conference on Neuromorphic Systems, 2026.
#
# This file is distributed under the same GPL terms as the DECOLLE repository.
# See the license file included with this repository.
# -----------------------------------------------------------------------------

from .base_model import *

class MLPDECOLLE(DECOLLEBase):
    def __init__(self,
                 input_shape,
                 Mhid=[256, 128],
                 out_channels=10,
                 alpha=[0.9],
                 beta=[0.85],
                 beta_sg = [10],
                 alpharp=[0.65],
                 wrp=[1.0],
                 dropout=[0.5],
                 deltat=1000,
                 lc_ampl=[0.5],
                 lif_layer_type=LIFLayer,
                 method='rtrl',
                 with_output_layer=False,
                 with_bias=True):

        self.with_output_layer = with_output_layer
        self.num_layers = len(Mhid) + (1 if with_output_layer else 0)
        self.with_bias = with_bias

        # Expand hyperparameters to match number of layers
        self.alpha = alpha * self.num_layers if len(alpha) == 1 else alpha
        self.beta = beta * self.num_layers if len(beta) == 1 else beta
        self.beta_sg = beta_sg * self.num_layers if len(beta_sg) == 1 else beta_sg
        self.alpharp = alpharp * self.num_layers if len(alpharp) == 1 else alpharp
        self.wrp = wrp * self.num_layers if len(wrp) == 1 else wrp
        self.dropout = dropout * self.num_layers if len(dropout) == 1 else dropout
        self.lc_ampl = lc_ampl * self.num_layers if lc_ampl is not None else None

        self.deltat = deltat
        self.method = method

        self.input_shape = input_shape
        input_size = int(np.prod(input_shape))  # flatten input

        self.Mhid = [input_size] + Mhid
        self.out_channels = out_channels
        self.lif_layer_type = [lif_layer_type] * self.num_layers

        super(MLPDECOLLE, self).__init__()

        # MLP-only, no conv/pool layers
        self.pool_layers = nn.ModuleList([nn.Sequential()] * self.num_layers)
        self.dropout_layers = nn.ModuleList()

        self.build_mlp_stack(self.Mhid, out_channels)

        if with_output_layer:
            self.build_output_layer(self.Mhid, out_channels)

    def build_mlp_stack(self, Mhid, out_channels):
        for i in range(self.num_layers if not self.with_output_layer else self.num_layers - 1):
            base_layer = nn.Linear(Mhid[i], Mhid[i + 1], bias=self.with_bias)
            layer = self.lif_layer_type[i](base_layer,
                                           alpha=self.alpha[i],
                                           beta=self.beta[i],
                                           beta_sg = self.beta_sg[i],
                                           alpharp=self.alpharp[i],
                                           wrp=self.wrp[i],
                                           deltat=self.deltat,
                                           do_detach=(self.method == 'rtrl'))
            
            

            if self.lc_ampl is not None:
                readout = nn.Linear(Mhid[i + 1], out_channels, bias=self.with_bias)
                for param in readout.parameters():
                    param.requires_grad = False
                self.reset_lc_parameters(readout, self.lc_ampl[i])
            else:
                readout = nn.Identity()

            dropout_layer = nn.Dropout(self.dropout[i]) if self.dropout[i] > 0.0 else nn.Identity()

            self.LIF_layers.append(layer)
            self.readout_layers.append(readout)
            self.dropout_layers.append(dropout_layer)

    def build_output_layer(self, Mhid, out_channels):
        i = self.num_layers - 1
        base_layer = nn.Linear(Mhid[i], out_channels)
        layer = self.lif_layer_type[-1](base_layer,
                                        alpha=self.alpha[i],
                                        beta=self.beta[i],
                                        beta_sg = self.beta_sg[i],
                                        alpharp=self.alpharp[i],
                                        wrp=self.wrp[i],
                                        deltat=self.deltat,
                                        do_detach=(self.method == 'rtrl'))

        readout = nn.Identity()
        dropout_layer = nn.Dropout(self.dropout[i]) if self.dropout[i] > 0.0 else nn.Identity()

        self.LIF_layers.append(layer)
        self.readout_layers.append(readout)
        self.dropout_layers.append(dropout_layer)
        self.pool_layers.append(nn.Sequential())

    def init(self, data_batch, burnin = None):
        '''
        Necessary to reset the state of the network whenever a new batch is presented
        '''
        
        if burnin is None:
            
            burnin = self.burnin

            
   
        if self.requires_init is False:
            return
        for l in self.LIF_layers:
            l.state = None
        with torch.no_grad():
          
            for t in (range(0,max(burnin,1))):
                data_batch_t = data_batch[:,t]
               
                out_ = self.step(data_batch_t)

        for l in self.LIF_layers: state_detach(l.state)

        return [l.state for l in self.LIF_layers]

    def init_feature(self, data_batch, start_layer, burnin=None):
        '''
        Resets and initializes the network state for feature replay.
        Only layers from `start_layer` onward are used during burn-in.
        
        Args:
            data_batch: [batch_size, timesteps, dim]
            start_layer: int, index of the feature layer where replay begins
            burnin: optional number of timesteps to run for burn-in
        Returns:
            List of states for all layers (some may still be None)
        '''
        if burnin is None:
            burnin = self.burnin
    
        if not self.requires_init:
            return
    
        # Reset state for all layers
        for l in self.LIF_layers:
            l.state = None
    
        # Run burn-in through the feature replay path
        with torch.no_grad():
            for t in range(0, max(burnin, 1)):
                data_batch_t = data_batch[:, t]
                _ = self.step_feature(data_batch_t, start_layer=start_layer)
    
        # Safely detach only initialized states
        for l in self.LIF_layers[start_layer:]:
            if l.state is not None:
                state_detach(l.state)
    
        return [l.state for l in self.LIF_layers]

    def step(self, input, *args, **kwargs):
        s_out, r_out, u_out = [], [], []
        input = input.view(input.size(0), -1)  # flatten input

        for i, (lif, pool, ro, do) in enumerate(zip(self.LIF_layers, self.pool_layers, self.readout_layers, self.dropout_layers)):
            s, u = lif(input)
            u_p = pool(u)
            if i + 1 == self.num_layers and self.with_output_layer:
                s_ = sigmoid(u_p)
                sd_ = u_p
            else:
                s_ = lif.sg_function(u_p, self.beta_sg[i])
                
                sd_ = do(s_)
            r_ = ro(sd_)

            s_out.append(s_)
            r_out.append(r_)
            u_out.append(u_p)

            input = s_.detach() if lif.do_detach else s_

        return s_out, r_out, u_out

    def step_feature(self, feature_input, start_layer):
        """
        Perform a forward step starting from a given intermediate layer (for feature replay).
    
        Args:
            feature_input: torch.Tensor of shape [batch_size, feature_dim]
                           Feature input to be injected at layer index `start_layer`
            start_layer: int, index of the layer to start replay from (e.g., 1 or 2)
    
        Returns:
            s_out, r_out, u_out: lists of outputs for layers start_layer to end
        """
        s_out, r_out, u_out = [], [], []
    
        input = feature_input
    
        for i in range(start_layer, self.num_layers):
            lif = self.LIF_layers[i]
            pool = self.pool_layers[i]
            ro = self.readout_layers[i]
            do = self.dropout_layers[i]
    
            s, u = lif(input)
            u_p = pool(u)
    
            if i + 1 == self.num_layers and self.with_output_layer:
                s_ = torch.sigmoid(u_p)
                sd_ = u_p
            else:
                s_ = lif.sg_function(u_p, self.beta_sg[i])
                sd_ = do(s_)
    
            r_ = ro(sd_)
    
            s_out.append(s_)
            r_out.append(r_)
            u_out.append(u_p)
    
            input = s_.detach() if lif.do_detach else s_
    
        return s_out, r_out, u_out
