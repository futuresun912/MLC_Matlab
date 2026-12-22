function [ap,score]=mlc_rank(S,T)
%MLC_RANK Example-averaged AP and fraction of correctly ordered pairs.
% Only examples having both classes are eligible. Tied pairs are errors.
% For AP, ties in descending scores prefer the earlier label row.
T=mlc_binary(T);
validateattributes(S,{'numeric','logical'},{'real','finite','size',size(T)});
L=size(T,1); npos=full(sum(T,1)); ids=find(npos>0 & npos<L);
ap=0; score=0;
if isempty(ids), return; end
step=max(1,floor(2^18/L));
for b=1:step:numel(ids)
    k=ids(b:min(numel(ids),b+step-1)); p=npos(k);
    [s,order]=sort(full(double(S(:,k))),1,'descend');
    truth=full(T(:,k));
    ranked=reshape(truth(bsxfun(@plus,order,L*(0:numel(k)-1))),L,[]);
    depth=(1:L)'; pos=cumsum(ranked,1);
    ap=ap+sum(sum(bsxfun(@rdivide,pos,depth).*ranked,1)./p);
    if nargout>1
        % Negatives strictly after the last row of the current tie group.
        ends=[s(1:end-1,:)~=s(2:end,:); true(1,numel(k))];
        idx=reshape(1:numel(ends),size(ends)); idx(~ends)=numel(ends);
        last=flipud(cummin(flipud(idx),1));
        neg=bsxfun(@minus,depth,pos);
        wins=bsxfun(@minus,L-p,reshape(neg(last),size(ends)));
        score=score+sum(sum(wins.*ranked,1)./(p.*(L-p)));
    end
end
ap=ap/numel(ids); score=score/numel(ids);
end
