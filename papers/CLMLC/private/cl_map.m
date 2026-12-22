function [Z,map] = cl_map(X,map)
%CL_MAP Learn row scaling or a bounded nonlinear map on training rows.
if nargin<2
    map.width = size(X,2);
    map.binary = all(nonzeros(X)==1);
    if ~map.binary
        map.mu = full(mean(X,1));
        map.scale = full(std(X,0,1));
        map.scale(map.scale<eps) = 1;
        map.landmarks = [];
    end
end
if map.binary
    Z = cl_normalize(X);
else
    U = max(-4,min(4,(full(X)-map.mu)./map.scale));
    U = U/sqrt(size(U,2));
    if nargin<2
        id = randperm(size(U,1),min(384,size(U,1)));
        map.landmarks = U(id,:);
        map.dist = sum(map.landmarks.^2,2)';
        K = exp(-max(0,map.dist'+map.dist-2*(map.landmarks*map.landmarks'))*.65);
        map.R = chol((K+K')/2+1e-6*eye(numel(id)));
    end
    K = exp(-max(0,sum(U.^2,2)+map.dist-2*(U*map.landmarks'))*.65);
    Z = [0.6*U 3*(K/map.R)];
end
end
