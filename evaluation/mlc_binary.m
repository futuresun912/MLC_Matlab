function Y=mlc_binary(Y,expected)
%MLC_BINARY Validate a label matrix and map either 0/1 or -1/+1 to logical.
if ~(isnumeric(Y)||islogical(Y)) || ~isreal(Y) || ~ismatrix(Y) || isempty(Y)
    error('MLC:Labels','Expected a nonempty real labels-by-examples matrix.');
end
if nargin>1 && ~isequal(size(Y),expected)
    error('MLC:Size','The label matrices must have identical sizes.');
end
if islogical(Y), return; end
% Do not create a dense complement for sparse inputs.
v=Y;
if issparse(Y), v=nonzeros(Y); end
if any(v(:)~=0 & v(:)~=1 & v(:)~=-1) || ...
        (any(v(:)==-1) && nnz(Y)~=numel(Y))
    error('MLC:Labels','Use either 0/1 or -1/+1 labels.');
end
Y=(Y==1);
end
