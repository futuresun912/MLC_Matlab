function cl_finite(X)
%CL_FINITE Do not materialize a dense true matrix for implicit sparse zeros.
if issparse(X), X = nonzeros(X); end
if ~all(isfinite(X(:)))
    error('CLMLC:Finite','Expected finite features.');
end
end
