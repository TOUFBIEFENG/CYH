function [ch_ot, ch_of] = gen_shared_clock_pair(p, L, mode, opts, L_otfs_s, L_ofdm_s)
%GEN_SHARED_CLOCK_PAIR 按两个波形的原生帧起点，从同一条离散信道轨迹取样。
%   调用者只需为每条轨迹设置一次随机种子。相同样点号共用同一信道状态。
%   仅在帧起点更新信道。帧内相位仍由 apply_channel 按帧首多普勒演化。
validateattributes(L, {'numeric'}, {'scalar','real','finite','positive','integer'});
validateattributes(L_otfs_s, {'numeric'}, {'scalar','real','finite','positive','integer'});
validateattributes(L_ofdm_s, {'numeric'}, {'scalar','real','finite','positive','integer'});
if isempty(opts), opts = struct(); end
assert(~isfield(opts,'dt_samples') && ~isfield(opts,'sample_times'), ...
    'Clock lengths already define all sample times.');
idx = (0:L-1).';
[stamps, ~, map] = unique([idx * double(L_otfs_s); idx * double(L_ofdm_s)]);
opts.sample_times = stamps;
ch = gen_dd_channel_seq(p, numel(stamps), mode, opts);
ch_ot = ch(map(1:L));
ch_of = ch(map(L+1:end));
end
