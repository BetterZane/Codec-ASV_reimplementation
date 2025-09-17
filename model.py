'''
This is the ECAPA-TDNN model.
This model is modified and combined based on the following three projects:
  1. https://github.com/clovaai/voxceleb_trainer/issues/86
  2. https://github.com/lawlict/ECAPA-TDNN/blob/master/ecapa_tdnn.py
  3. https://github.com/speechbrain/speechbrain/blob/96077e9a1afff89d3f5ff47cab4bca0202770e4f/speechbrain/lobes/models/ECAPA_TDNN.py

'''

import math, torch, torchaudio
import torch.nn as nn
import torch.nn.functional as F
from encodec import EncodecModel
from encodec.utils import convert_audio

class SEModule(nn.Module):
    def __init__(self, channels, bottleneck=128):
        super(SEModule, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            # nn.BatchNorm1d(bottleneck), # I remove this layer
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
            )

    def forward(self, input):
        x = self.se(input)
        return input * x

class Bottle2neck(nn.Module):

    def __init__(self, inplanes, planes, kernel_size=None, dilation=None, scale = 8):
        super(Bottle2neck, self).__init__()
        width       = int(math.floor(planes / scale))
        self.conv1  = nn.Conv1d(inplanes, width*scale, kernel_size=1)
        self.bn1    = nn.BatchNorm1d(width*scale)
        self.nums   = scale -1
        convs       = []
        bns         = []
        num_pad = math.floor(kernel_size/2)*dilation #计算卷积的填充数量，以保持输入和输出的尺寸一致
        for i in range(self.nums):
            convs.append(nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation, padding=num_pad))  # 每个scale都 只负责一部分通道。
            bns.append(nn.BatchNorm1d(width))
        self.convs  = nn.ModuleList(convs)
        self.bns    = nn.ModuleList(bns)
        self.conv3  = nn.Conv1d(width*scale, planes, kernel_size=1)
        self.bn3    = nn.BatchNorm1d(planes)
        self.relu   = nn.ReLU()
        self.width  = width
        self.se     = SEModule(planes)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.bn1(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
          if i==0:
            sp = spx[i]
          else:
            sp = sp + spx[i]
          sp = self.convs[i](sp)
          sp = self.relu(sp)
          sp = self.bns[i](sp)
          if i==0:
            out = sp
          else:
            out = torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]),1)

        out = self.conv3(out)
        out = self.relu(out)
        out = self.bn3(out)
        
        out = self.se(out)
        out += residual
        return out 

class PreEmphasis(torch.nn.Module):

    def __init__(self, coef: float = 0.97):
        super().__init__()
        self.coef = coef
        self.register_buffer(
            'flipped_filter', torch.FloatTensor([-self.coef, 1.]).unsqueeze(0).unsqueeze(0)
        )

    def forward(self, input: torch.tensor) -> torch.tensor:

        input = input.unsqueeze(1)
        input = F.pad(input, (1, 0), 'reflect')
        return F.conv1d(input, self.flipped_filter).squeeze(1)

class FbankAug(nn.Module):

    def __init__(self, freq_mask_width = (0, 8), time_mask_width = (0, 10)):
        self.time_mask_width = time_mask_width
        self.freq_mask_width = freq_mask_width
        super().__init__()

    def mask_along_axis(self, x, dim):
        original_size = x.shape
        batch, fea, time = x.shape
        if dim == 1:
            D = fea
            width_range = self.freq_mask_width
        else:
            D = time
            width_range = self.time_mask_width

        mask_len = torch.randint(width_range[0], width_range[1], (batch, 1), device=x.device).unsqueeze(2)
        mask_pos = torch.randint(0, max(1, D - mask_len.max()), (batch, 1), device=x.device).unsqueeze(2)
        arange = torch.arange(D, device=x.device).view(1, 1, -1)
        mask = (mask_pos <= arange) * (arange < (mask_pos + mask_len))
        mask = mask.any(dim=1)

        if dim == 1:
            mask = mask.unsqueeze(2)
        else:
            mask = mask.unsqueeze(1)
            
        x = x.masked_fill_(mask, 0.0)
        return x.view(*original_size)

    def forward(self, x):    
        x = self.mask_along_axis(x, dim=2)
        x = self.mask_along_axis(x, dim=1)
        return x

class Encodec_Embedding(nn.Module):
    def __init__(self, target_bandwidth = 6.0,embd_init =1, embd_fuse=3,aug=False, channels=1, ):
        super().__init__()
        self.model = EncodecModel.encodec_model_24khz().cuda()
        self.model.set_target_bandwidth(target_bandwidth)
        self.channels = channels
        # codebook_weight = torch.stack([
        #     layer._codebook.embed for layer in self.model.quantizer.vq.layers
        # ], dim=0)  #[32, 1024, 128]
        codebook_weight = torch.stack([
            layer._codebook.embed.data for layer in self.model.quantizer.vq.layers
        ], dim=0)  #[32, 1024, 128]
        self.embd_init = embd_init
        self.embd_fuse = embd_fuse
        if self.embd_init ==1:
            self.all_codebook_embeds = nn.Parameter(codebook_weight, requires_grad=False)
        elif self.embd_init ==2:
            self.all_codebook_embeds = nn.Parameter(torch.randn_like(codebook_weight), requires_grad=True)
        elif self.embd_init ==3:
            self.all_codebook_embeds = nn.Parameter(codebook_weight, requires_grad=True)

        Nq, I, D =codebook_weight.shape
        if self.embd_fuse ==1:
            self.project = nn.Linear(Nq*D, 128) #直接对原始128维进行拼接
        elif self.embd_fuse ==2:
            # self.project = nn.Linear(D, 128) ## 一共32层，前4层投影到512维，5-8投影到256维，9-12投影到128维，13-16投影到64维，以此类推，然后所有的拼接起来，再投影到128维
            proj_dim = []
            # for i in range(Nq):
            #     if 0 <= i < 4:      proj_dim.append(512)
            #     elif 4 <= i < 8:    proj_dim.append(256)
            #     elif 8 <= i < 12:   proj_dim.append(128)
            #     elif 12 <= i < 16:  proj_dim.append(64)
            #     elif 16 <= i < 20:  proj_dim.append(32)
            #     elif 20 <= i < 24:  proj_dim.append(16)
            #     elif 24 <= i < 28:  proj_dim.append(8)
            #     else:               proj_dim.append(4)   # 28-31
            proj_dim = [512 // (2 ** min(i // 4, 7)) for i in range(Nq)]
            self.proj_layers = nn.ModuleList(
                [nn.Linear(D, pd) for pd in proj_dim]
            )
            total_dim = sum(proj_dim)
            self.project = nn.Linear(total_dim, 128)
        elif self.embd_fuse ==3:
            self.layer_weights = nn.Parameter(torch.ones(Nq)/Nq, requires_grad=True) # 对所有层的codebook embedding取加权求和，为保证weights为正，须取softmax

        # print('All codebook embeddings shape:', self.all_codebook_embeds.shape)
    def forward(self, waveform,aug=False):
        # 确保输入音频的采样率和通道数与模型匹配
        waveform = waveform.unsqueeze(1)
        with torch.no_grad():
            encoded_frames = self.model.encode(waveform)
        codes = torch.cat([encoded[0] for encoded in encoded_frames], dim=-1) #[256, 32, 600]
        B, Nq, T = codes.shape
        Nq, I, D = self.all_codebook_embeds.shape
        # all_codebook = self.all_codebook_embeds.unsqueeze(0)
        # codes_expanded = codes.unsqueeze(-1)
        # # Gather the embeddings for all codebooks and frames in one operation

        # frame_embeddings = torch.gather(
        #     all_codebook.expand(B, -1, -1, -1),  # [B, L, 1024, 128]
        #     dim=2,
        #     index=codes_expanded.expand(-1, -1, -1, all_codebook.size(-1))  # [B, L, T, 128]
        # )
        # # print ("Frame embeddings shape:", frame_embeddings.shape)
        # # print(frame_embeddings.shape)
        # speech_embedding = frame_embeddings.sum(dim=1).transpose(1, 2)  
        embeds = torch.gather(
        self.all_codebook_embeds.unsqueeze(0).expand(B, -1, -1, -1),  # [B, Nq, I, D]
        dim=2,
        index=codes.unsqueeze(-1).expand(-1, -1, -1, D)  # [B, Nq, T, D]
        )
        if aug==True and self.training==True:
        # 创建基础掩蔽 [B, Nq, T]
            mask = torch.ones(B, Nq, T, device=embeds.device)
            
            # 25% 的时间步需要掩蔽
            mask_mask = torch.rand(B, T, device=embeds.device) < 0.25
            
            if mask_mask.any():
                # 为需要掩蔽的时间步采样 k 值
                k_values = torch.where(
                    mask_mask,
                    torch.randint(1, Nq, (B, T), device=embeds.device),
                    torch.zeros(B, T, device=embeds.device, dtype=torch.long)
                )
                
                # 创建层索引 [1, Nq, 1]
                layer_idx = torch.arange(Nq, device=embeds.device).view(1, Nq, 1)
                
                # 创建掩蔽条件
                mask_condition = (layer_idx < k_values.unsqueeze(1)) & mask_mask.unsqueeze(1)
                mask[mask_condition] = 0
                
                # 应用掩蔽
                embeds = embeds * mask.unsqueeze(-1)
    
        
        if self.embd_fuse == 1:
        # 方法1: 直接拼接所有层的128维嵌入
        # embeds: [B, Nq, T, D] -> [B, T, Nq*D]
            fused = embeds.permute(0, 2, 1, 3).reshape(B, T, Nq * D)
            output = self.project(fused)  # [B, T, 128]
        
        elif self.embd_fuse == 2:
            # 方法2: 每层先投影到不同维度再拼接
            # 对每一层进行单独处理
            projected_layers = []
            for i in range(Nq):
                # 提取第i层的嵌入: [B, T, D]
                layer_emb = embeds[:, i, :, :]  # [B, T, D]
                # 通过对应的投影层
                proj_emb = self.proj_layers[i](layer_emb)  # [B, T, proj_dim[i]]
                projected_layers.append(proj_emb)
            
            # 在特征维度上拼接: [B, T, total_dim]
            fused = torch.cat(projected_layers, dim=-1)
            output = self.project(fused)  # [B, T, 128]
            
        elif self.embd_fuse == 3:
            # 方法3: 加权求和
            # 计算softmax权重确保为正且和为1
            weights = torch.softmax(self.layer_weights, dim=0)  # [Nq]
            
            # 对每一层嵌入进行加权
            # weights: [Nq] -> [1, Nq, 1, 1] 用于广播
            weighted_embeds = embeds * weights.view(1, Nq, 1, 1)
            
            # 在层维度上求和: [B, Nq, T, D] -> [B, T, D]
            fused = weighted_embeds.sum(dim=1) # [B, T, D]
            
            # 可选: 如果需要进一步投影
            output = fused  # 或者使用一个投影层: self.project(fused)
        
    # return output

        # speech_embedding = frame_embeddings.transpose(1, 2).flatten(2).transpose(1, 2)
        return output.transpose(1, 2)  # [B, 128, T]


class Speech_Embedding(nn.Module):
    def __init__(self, pre_method, embd_init, embd_fuse, aug):
        super(Speech_Embedding, self).__init__()
        self.pre_method = pre_method
        self.aug = aug
        self.torchfbank = torch.nn.Sequential(
            PreEmphasis(),            
            torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400, hop_length=160, \
                                                 f_min = 20, f_max = 7600, window_fn=torch.hamming_window, n_mels=80), # fmin 梅尔频谱最低频，fmax 梅尔频谱最高频
            )
        self.encodec_tokens = torch.nn.Sequential(    
            torchaudio.transforms.Resample(16000, 24000),        
            Encodec_Embedding(target_bandwidth=24.0, embd_init=embd_init,embd_fuse=embd_fuse,aug=aug, channels=1),  # 24kbps
            )
        self.specaug = FbankAug() # Spec augmentation
    def forward(self, x):
        if self.pre_method == 'MFCC':
            with torch.no_grad():    # 禁用梯度计算
                x = self.torchfbank(x)+1e-6
                x = x.log()   
                x = x - torch.mean(x, dim=-1, keepdim=True) #对每个特征向量减去其均值，进行归一化处理
                if (self.aug == True) and (self.training == True):
                    x = self.specaug(x)
        elif self.pre_method=='ENCODEC':
            with torch.no_grad():    # 禁用梯度计算
                x = self.encodec_tokens(x)     # 输入采样率 (No Augmentation for ENCODEC here)

        else:
            raise ValueError(f"Invalid pre_method: '{self.pre_method}'. Supported methods are 'MFCC' and 'ENCODEC'.")
        return x
    
    
class ECAPA_TDNN(nn.Module):

    def __init__(self, in_C, C):

        super(ECAPA_TDNN, self).__init__()

        self.conv1  = nn.Conv1d(in_channels=in_C, out_channels=C, kernel_size=5, stride=1, padding=2)
        self.relu   = nn.ReLU()
        self.bn1    = nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        # I fixed the shape of the output from MFA layer, that is close to the setting from ECAPA paper.
        self.layer4 = nn.Conv1d(3*C, 1536, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(), # I add this layer
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
            )
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, 256)
        self.bn6 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x+x1)
        x3 = self.layer3(x+x1+x2)

        x = self.layer4(torch.cat((x1,x2,x3),dim=1))
        x = self.relu(x)

        t = x.size()[-1]

        global_x = torch.cat((x,torch.mean(x,dim=2,keepdim=True).repeat(1,1,t), torch.sqrt(torch.var(x,dim=2,keepdim=True).clamp(min=1e-4)).repeat(1,1,t)), dim=1)
        
        w = self.attention(global_x)

        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt( ( torch.sum((x**2) * w, dim=2) - mu**2 ).clamp(min=1e-4) )

        x = torch.cat((mu,sg),1)
        x = self.bn5(x)
        x = self.fc6(x)
        x = self.bn6(x)

        return x
