function s = occ_output(S,c)
% A template can replace the unrestricted set only by a strict score gain.
s = S+c.offset;
if c.bonus>0 && ~isempty(c.sets)
    [v,idx] = max(c.sets*s+c.bonus*c.support,[],1);
    cols = find(v>sum(max(s,0),1));
    if ~isempty(cols)
        pos = c.sets(idx(cols),:)'~=0;
        s(:,cols) = (2*full(double(pos))-1).*max(abs(s(:,cols)),eps);
    end
end
if c.force
    cols = find(~any(s>=0,1));
    if ~isempty(cols)
        [~,j] = max(S(c.active,cols),[],1);
        rows = c.active(j);
        s(sub2ind(size(s),rows(:),cols(:))) = 0;
    end
end
end
