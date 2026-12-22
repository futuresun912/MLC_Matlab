function [sets,support] = occ_templates(Y)
% Count full bit vectors without representing a label set as a double.
sets = [];
support = [];
if size(Y,2)>256, return; end
[B,~,id] = unique(logical(Y),'rows');
count = accumarray(id,1);
[freq,ranked] = sort(count,'descend');
keep = min(128,nnz(freq>=2));
if keep>0
    sets = sparse(double(B(ranked(1:keep),:)));
    support = log(freq(1:keep));
end
end
