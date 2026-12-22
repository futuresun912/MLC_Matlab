function [P,S,rankScore] = occ_enhanced_predict(m,X,batch)
% S contains signed, post-calibration margins, including for ensembles.
P = zeros(m.labels,size(X,1));
if nargout>1, S = P; end
if nargout>2, rankScore = P; end
weighted = m.ensemble && isfield(m.chains{1},'weight');
if weighted
    mass = zeros(m.labels,1);
    for k=1:numel(m.chains), mass=mass+m.chains{k}.weight; end
end
for first=1:batch:size(X,1)
    rows = first:min(size(X,1),first+batch-1);
    r = zeros(m.labels,numel(rows));
    for i=1:numel(m.chains)
        score = occ_response(m.chains{i},X(rows,:),m.options.ridgeThreshold);
        if weighted, score = score.*m.chains{i}.weight; end
        r = r+score;
    end
    if weighted, r = r./mass; else, r = r/numel(m.chains); end
    if isfield(m,'margin')
        z = m.margin;
        a = m.calibration.margin;
        r = (1-a)*r + a*(full(X(rows,z.columns)*z.W)' + z.b);
    elseif isfield(m,'shared')
        [A,B] = occ_shared_predict(m.shared,X(rows,:));
        w = m.calibration.mix;
        r = (1-w)*r + w*(A + m.calibration.local*(B-A));
    end
    if nargout>2, rankScore(:,rows) = r; end
    values = occ_output(r,m.calibration);
    P(:,rows) = double(values>=0);
    if nargout>1, S(:,rows) = values; end
end
end
