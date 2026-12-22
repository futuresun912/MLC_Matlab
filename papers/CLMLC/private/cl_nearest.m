function [id,loss,tiles] = cl_nearest(X,C,compact,lean,partial,tiles)
%CL_NEAREST Assign rows to centres with bounded distance workspace.
% With partial=true, return the winning score before adding row norms.
% Only cl_kmeans passes tiles, while X stays fixed between iterations.
if nargin<6, tiles = []; end
if nargin<5, partial = false; end
if nargin<4, lean = false; end
if nargin<3, compact = false; end
n = size(X,1);
id = zeros(n,1);
if nargout>1, loss = zeros(n,1); end
bias = sum(C.^2,2)';
% Target one MiB per distance tile in compact mode. At least one
% observation is processed even for very large numbers of centres.
capacity = 2^20;
if compact, capacity = 2^17; end
% Halve the compact tile again and avoid a second distance-sized
% multiplication. Scaling by -2 is exact for finite normal centres.
if lean
    C = -2*C;
    capacity = 2^16;
end
block = max(1,floor(capacity/size(C,1)));
if partial && lean && n>0 && n<=block
    % Most small designs fit into one tile. Avoid a full row gather.
    [loss,id] = min(bias+X*C',[],2);
    return
end
% Cache row gathers only, never distances. An empty-cluster removal
% can change the block size, requiring new partition boundaries.
if nargout>=3 && n>block && (isempty(tiles) || tiles.width~=block)
    tiles = struct('width',block);
    tiles.rows = cell(1,ceil(n/block));
    for j=1:numel(tiles.rows)
        tiles.rows{j} = X(1+(j-1)*block:min(n,j*block),:);
    end
end
for a=1:block:n
    rows = a:min(n,a+block-1);
    if lean && ~isempty(tiles)
        [v,id(rows)] = min(bias+tiles.rows{1+(a-1)/block}*C',[],2);
    elseif lean
        [v,id(rows)] = min(bias+X(rows,:)*C',[],2);
    else
        [v,id(rows)] = min(bias-2*(X(rows,:)*C'),[],2);
    end
    if nargout>1
        if partial
            loss(rows) = v;
        else
            loss(rows) = max(0,v+sum(X(rows,:).^2,2));
        end
    end
end
end
