# Fleet-shared fruit belief map (agsim.coordination.base.FruitBelief), SoA arrays of length M.
# Arrays are flattened row-major. frame: header.frame_id (normally "map").
std_msgs/Header header
uint32 m
float64[] est_pos          # M*3
float64[] cov              # M*9
int32[] n_obs              # M
float64[] last_seen        # M, sim seconds
int8[] status              # M, BeliefStatus: 0 candidate,1 confirmed,2 assigned,3 picked,4 failed,5 rejected
float32[] ripeness         # M
float32[] score            # M
int32[] tree_id            # M
int32[] gt_id              # M (METRICS ONLY)
int32[] attempts           # M
float32[] best_visibility  # M
