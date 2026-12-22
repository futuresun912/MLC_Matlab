function b = pacc_prototype_fit(X,Y,features)
% Fit axis-aligned regions when continuous attributes use comparable units.
% Singleton rows get more initial weight. Iterative soft reallocation can
% discount positive labels inconsistent with the estimated region.
% Never use generator parameters, feature roles or clean memberships.
[~,L] = size(Y);
wt = Y./max(1,sum(Y,2)).^3;
b = cell(1,L);
for iter=1:5
    for j=1:L
        f=features{j};
        if isempty(f) || ~any(Y(:,j)), continue; end
        Z=full(X(:,f));
        a.f=f;
        a.base=mean(Z,1);
        a.std=max(1e-6,std(Z,0,1));
        z=wt(:,j);
        if sum(z)<1e-6, z=Y(:,j);end
        z=z/sum(z);
        a.center=z'*Z;
        mass=1/sum(z.^2);
        a.scale=sqrt(max(1e-8,mean(z'*((Z-a.center).^2))*(1+1/max(1,mass-1))));
        a.mass=mass;
        % Shrink midranges toward the mean, correcting small-sample widths.
        core=Z(z>0.50*max(z),:);
        if size(core,1)>=4
            hi=max(core,[],1); lo=min(core,[],1);
            a.center=.85*(hi+lo)/2+.15*mean(core,1);
            a.scale=max(1e-5,mean(hi-lo)/sqrt(12)*(size(core,1)+1)/(size(core,1)-1));
        end
        b{j}=a;
    end
    if iter==5, break; end
    [~,z]=pacc_prototype_scores(b,X);
    z=11*z+7*Y;
    wt=exp(z-max(z,[],2));
    wt=wt./sum(wt,2);
end
end
