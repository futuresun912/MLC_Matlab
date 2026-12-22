function G = mlsf_kernel(A,B,v7)
% Bound dense distance and exponential temporaries for long designs.
% Keep landmark order fixed and evaluate the same kernel per row.
if nargin>=3 && v7 && size(A,1)*size(B,1)>2^19
    n = size(A,1);
    h = size(B,1);
    tile = max(1,floor(2^15/h));
    norms = sum(B.^2,2)';
    G = zeros(n,h);
    for first=1:tile:n
        rows = first:min(n,first+tile-1);
        Z = A(rows,:);
        D = Z*B';
        E = exp(-.25*max(0,sum(Z.^2,2)+norms-2*D));
        R = E.*E;
        G(rows,:) = .5*(R.*R)+.35*E+.15*D;
    end
    return
end
D = A*B';
R = max(0,sum(A.^2,2)+sum(B.^2,2)'-2*D);
if nargin>=3 && v7
    % exp(-r) = exp(-r/4)^4. Reuse the broader kernel evaluations.
    B = exp(-.25*R);
    R = B.*B;
    G = .5*(R.*R)+.35*B+.15*D;
else
    G = .5*exp(-R)+.35*exp(-.25*R)+.15*D;
end
end
