function path = occ_reorder_v2(old,R,ease,boost)
% Use the COS rank as a prior and put predictable parents earlier.
old = reshape(old,1,[]);
L = numel(old);
path = zeros(1,L);
prior = (L-(1:L))/max(1,L-1);
used = false(1,L);
links = zeros(1,L);
e = reshape(ease(old),1,[]);
if L<2 || max(e)==0 || boost==0
    path = old;
    return
end
for t=1:L
    merit = e+.5*links;
    merit(used) = 0;
    score = (1-boost)*prior+boost*merit/max(eps,max(merit));
    score(used) = -Inf;
    [~,idx] = max(score);
    used(idx) = true;
    path(t) = old(idx);
    links = max(links,e(idx)*abs(R(path(t),old)));
end
end
