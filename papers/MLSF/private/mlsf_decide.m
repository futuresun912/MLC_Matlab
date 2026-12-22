function pred = mlsf_decide(m,S,c)
ratio = m.prior/max(eps,mean(m.prior));
if isfield(c,'cubic') && c.cubic
    ratio = max(.04,min(1,ratio/4));
else
    ratio = max(.04,min(4,ratio));
end
cut = c.threshold*ratio.^c.exponent;
if isfield(c,'tailExponent')
    low = ratio<1;
    cut(low) = c.threshold*ratio(low).^c.tailExponent;
end
if isfield(c,'labelScale')
    cut = cut.*c.labelScale;
end
if isfield(c,'v9Scale')
    cut = cut.*c.v9Scale;
end
pred = S>=cut;
if isfield(c,'singleRatio')
    % Lower the cutoff only if exactly one active label then qualifies.
    relaxed = (S>=c.singleRatio*cut) & m.prior>0;
    promote = ~any(pred,1) & sum(relaxed,1)==1;
    pred(:,promote) = relaxed(:,promote);
end
if c.bonus>0 && ~isempty(m.support)
    margin = S-cut;
    % Compare the best unrestricted additive score with supported sets.
    for start=1:256:size(S,2)
        ids = start:min(start+255,size(S,2));
        D = margin(:,ids);
        [v,id] = max(m.sets*D+c.bonus*m.support,[],1);
        use = v>sum(max(0,D),1);
        if any(use), pred(:,ids(use)) = m.sets(id(use),:)'~=0; end
    end
end
pred(m.prior==0,:) = false;
pred(m.prior==1,:) = true;
if m.nonempty && ~strcmp(m.options.classifier,'libsvm') && ...
        (~isfield(c,'allowEmpty') || ~c.allowEmpty)
    ids = find(~any(pred,1));
    if ~isempty(ids)
        eligible = find(m.prior>0);
        [~,idx] = max(S(eligible,ids),[],1);
        label = eligible(idx);
        pred(sub2ind(size(pred),label(:),ids(:))) = true;
    end
end
end
