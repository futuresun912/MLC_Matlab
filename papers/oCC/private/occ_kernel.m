function K = occ_kernel(X,Z,fast)
% Mixed radial and linear kernel on the node's selected columns.
s = max(1,size(X,2));
if nargin<3 || ~fast
    dot = (X*Z')/s;
    D = max(0,sum(X.^2,2)/s+sum(Z.^2,2)'/s-2*dot);
    K = .5*exp(-D)+.35*exp(-.25*D)+.15*dot;
    return
end
% The narrow RBF equals the fourth power of the wide RBF. Keep the
% training and query paths identical. Only block large sample matrices.
m = size(X,1);
h = size(Z,1);
normZ = sum(Z.^2,2)'/s;
if m*h<=2^17
    K = block(X,Z,s,normZ);
else
    K = zeros(m,h);
    step = max(1,floor(2^15/h));
    for start=1:step:m
        rows = start:min(start+step-1,m);
        K(rows,:) = block(X(rows,:),Z,s,normZ);
    end
end
end

function K = block(X,Z,s,normZ)
dot = (X*Z')/s;
D = max(0,sum(X.^2,2)/s+normZ-2*dot);
B = exp(-.25*D);
C = B.*B;
K = .5*(C.*C)+.35*B+.15*dot;
end
