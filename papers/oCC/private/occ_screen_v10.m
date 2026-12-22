function keep = occ_screen_v10(X,Y)
%OCC_SCREEN_V10 Train-only candidate columns before any dense Gram.
% Preserve each nonconstant label's strongest binary MI features first.
% Fill overlap and leftover slots by maximum MI over labels. Stable
% sorts use sampled-column order to break ties. Return that order.
limit = 1536;
n = size(X,1);
freq = full(sum(X,1));
eligible = find(freq>0 & freq<n);
if isempty(eligible)
    keep = 1;  % a zero-variance placeholder keeps the intercept-only fit
    return
end
if numel(eligible)<=limit
    keep = eligible;
    return
end
freq = full(sum(Y,1));
active = find(freq>0 & freq<n);
quota = floor(limit/max(1,numel(active)));
chosen = false(numel(eligible),1);
peak = zeros(numel(eligible),1);
% Never form a dense observations-by-features array. Target 2^19
% doubles per MI block, or one label if its vocabulary is larger.
width = max(1,floor(2^19/numel(eligible)));
for first=1:width:numel(active)
    labels = active(first:min(first+width-1,numel(active)));
    info = occ_mi(X(:,eligible),Y(:,labels));
    peak = max(peak,max(info,[],2));
    if quota>0
        [~,idx] = sort(info,1,'descend');
        chosen(idx(1:quota,:)) = true;
    end
end
left = limit-nnz(chosen);
if left>0
    peak(chosen) = -Inf;
    [~,idx] = sort(peak,'descend');
    chosen(idx(1:left)) = true;
end
keep = eligible(chosen);
end
