function m = CLMLC_pack(m)
%CLMLC_PACK Cache V9 constants for repeated small-batch prediction.
%   packed = CLMLC_pack(model) prepares a trained V8 or later model for repeated
%   CLMLC_predict calls. Feed predictions through the usual API. Keep
%   the result read-only. Repack the original after any model edits.
%   Binary models cache one extra copy of the shared coefficients for
%   sparse queries. The original model and its predictions are unchanged.
if ~isstruct(m) || ~isscalar(m) || ~isfield(m,'options') || ...
        ~isfield(m.options,'v8') || ~m.options.v8 || ~isfield(m,'shared')
    error('CLMLC:Pack','Expected a fitted V8 or later model.');
end
m.nonempty = full(m.nonempty);
cache.offset = m.center*m.projection;
cache.routeBias = sum(m.centres.^2,2)';
cache.routeCentres = -2*m.centres;
if m.map.binary
    cache.sharedT = m.shared';
end
m.packed = cache;
end
