function X = dd_assemble(data_syms, info)
%DD_ASSEMBLE 按资源分配把数据符号和导频填入 DD 网格
%   X = dd_assemble(data_syms, info)
%   data_syms : info.n_data 个数据符号（按列优先顺序填入数据位置）
%   info      : dd_layout 的输出
%   X         : M×N DD 域发送符号，保护带为 0，导频处为 info.pilot_amp

assert(numel(data_syms) == info.n_data, ...
    'dd_assemble: 数据符号数 %d 与数据位置数 %d 不一致', numel(data_syms), info.n_data);

X = zeros(info.M, info.N);
X(info.data_mask)  = data_syms(:);
X(info.pilot_mask) = info.pilot_amp;
end
