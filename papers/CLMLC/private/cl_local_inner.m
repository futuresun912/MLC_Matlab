function G = cl_local_inner(A,B,adaptive)
%CL_LOCAL_INNER Local training/query Gram, both inputs in feature-by-row form.
% Octave can spend more work indexing a sparse output than computing
% the dot products. Densify the left operand up to 8 MiB for
% moderately dense cells. Preserve the original product for MATLAB,
% dense or very sparse designs, and large temporary arrays.
cutoff = .035;
if nargin>=3 && adaptive && size(B,2)>=16, cutoff = .008; end
if issparse(A) && issparse(B) && numel(A)<=2^20 && ...
        nnz(B)>=cutoff*numel(B) && exist('OCTAVE_VERSION','builtin')
    G = full(A')*B;
else
    G = full(A'*B);
end
end
