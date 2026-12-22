function value=Ranking_score(Outputs,test_target)
%RANKING_SCORE One minus ranking loss. Ties count against the positive.
[~,value]=mlc_rank(Outputs,test_target);
end
