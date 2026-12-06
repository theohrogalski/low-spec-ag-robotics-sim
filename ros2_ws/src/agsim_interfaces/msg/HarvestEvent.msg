# A world event (env.events) or brain event (BrainEvent).
std_msgs/Header header       # stamp = event time
string source                # "world" | "brain"
string robot_id
string kind                  # e.g. fruit_picked, task_done, fruit_dropped ...
int64 task_id
int32 fruit_id               # -1 if n/a
string data_json             # remaining fields as JSON
