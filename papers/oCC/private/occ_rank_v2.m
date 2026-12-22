function score = occ_rank_v2(mi,Z,R,label,parents,weight)
% Approximate residual feature association conditional on up to four
% selected parents. Keep the original MI/CMI selector downstream.
mi = mi(:);
a = parents(:);
if isempty(a) || weight==0
    score = mi;
    return
end
[~,idx] = sort(abs(R(a,label)),'descend');
p = a(idx(1:min(4,numel(idx))));
H = R(p,p)+.1*eye(numel(p));
b = R(p,label);
A = Z(:,p);
T = A/H;
vx = max(1e-10,1-sum(T.*A,2));
vy = max(1e-10,1-b'*(H\b));
u = min(1,abs(Z(:,label)-T*b)./sqrt(vx*vy)).^2;
if max(u)==0
    score = mi;
    return
end
score = (1-weight)*mi+weight*(max(eps,max(mi))/max(u))*u;
end
