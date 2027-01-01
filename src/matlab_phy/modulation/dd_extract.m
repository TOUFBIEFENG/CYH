function data_syms = dd_extract(Y, info)
%DD_EXTRACT 从 DD 网格中按数据位置取出数据符号（dd_assemble 的逆过程）
%   data_syms = dd_extract(Y, info)
%   返回 info.n_data×1 列向量，顺序与 dd_assemble 一致

data_syms = Y(info.data_mask);
end
