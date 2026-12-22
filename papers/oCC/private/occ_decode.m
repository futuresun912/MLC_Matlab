function s = occ_decode(s,m)
%OCC_DECODE Adjust output margins after all parent decisions are fixed.
s = s + m.offset;
if ~m.force, return; end
empty = find(~any(s>=0,1));
if isempty(empty), return; end
[~,idx] = max(s(m.active,empty),[],1);
labels = m.active(idx);
s(sub2ind(size(s),labels(:),empty(:))) = 0;
end
