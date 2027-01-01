function info = dd_layout_data_only(p)
%DD_LAYOUT_DATA_ONLY 生成无导频、零保护带的全数据 DD 帧资源分配（工程稀疏导频跟踪帧）
%   info = dd_layout_data_only(p)
%   用于连续多帧传输中非锚点跟踪帧：整帧 M*N = 1024 格 100% 承载数据符号，
%   与 dd_assemble / dd_extract / det_ep / det_mrc_sic 接口完全兼容。

M = p.M;
N = p.N;

info.M          = M;
info.N          = N;
info.lp         = p.lp;
info.kp         = p.kp;
info.pilot_amp  = 0;
info.pilot_mask = false(M, N);
info.guard_mask = false(M, N);
info.data_mask  = true(M, N);
info.est_mask   = false(M, N);
info.n_data     = M * N;
end
