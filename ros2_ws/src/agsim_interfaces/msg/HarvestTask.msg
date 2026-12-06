# agsim.core.types.Task
int64 id
string kind                 # scout_tree | harvest_fruit | harvest_tree_side | transport | goto | recharge | unload
geometry_msgs/Point target  # world frame, metres
int32 tree_id
int32[] fruit_ids
int8 side                   # +1 / -1 side of row, 0 n/a
float64 priority
float64 deadline            # sim seconds; +inf allowed
string assigned_to          # "" = unassigned
string status               # open | assigned | active | done | failed
string meta_json            # Task.meta serialised as JSON ("{}" if empty)
