#include "deslearn.h"

using namespace std;

/* Lexicographic dominance for maximization */
bool dominates(Point* pt_1, Point* pt_2) {
    bool strictly_better = false;
    for (int i = 0; i < pt_1->size(); i++) {
        if ((*pt_1)[i] < (*pt_2)[i]) return false;
        if ((*pt_1)[i] > (*pt_2)[i]) strictly_better = true;
    }
    return strictly_better;
}

/*********************************************************/
/* --------- REINFORCEMENT LEARNING AGENT CLASS -------- */
/*********************************************************/

/* Constructor */
Agent::Agent(ReinfLearn &_rl, ExplorationMode _mode, DecayType _decay)
    :rl(_rl), mode(_mode), decay(_decay) {
    current_reward = 0;
    current_state = nullptr;
    previous_state = nullptr;
    update_fn = nullptr;

    lr = lr_I = 0.5f; lr_decay = 0.01f;
    er = er_I = 0.5f; er_decay = 0.01f;
    df = df_I = 0.5f; df_decay = -0.01f;

    if (decay == DecayType::linear) update_fn = &Agent::update_parameters_linear;
    else update_fn = &Agent::update_parameters_expon;
}

/* Destructor */
Agent::~Agent() {
    if (previous_state != nullptr) delete previous_state;
    if (current_state != nullptr) delete current_state;
}

/* Dynamically alter exploration and learning rate */
void Agent::update_parameters_linear() {
    er -= er_decay;
    lr -= lr_decay;
    df -= df_decay;
}

void Agent::update_parameters_expon() {
    lr = lr_I / (1.0f + lr_decay * rl.episode);
    er = er_I / (1.0f + er_decay * rl.episode);
    df = df_I / (1.0f + df_decay * rl.episode);
}

void Agent::update_parameters() { (this->*update_fn)(); }

/* Using the Q values, choose an action to take at the current state */
Action* ReinfLearn::get_best_action(SystemState& state) {
    string hash_id = system.hash_state(state);
    StateDetails* details = get_details(hash_id);
    vector<float>& values = details->q;
    float best = -infinity;
    int a = 0, best_at = 0;
    for (auto value : values) {
        if (value > best) { best_at = a; best = value; }
        a++;
    }
    return system.get_action(best_at);
}

/* Select a feasible action to perform at the current state */
Action* Agent::select_action(Actions &actions) {
    switch (mode)
    {
    case ExplorationMode::e_greedy: return epsilon_greedy(actions);
    case ExplorationMode::pareto: return pareto_selection(actions);
    default:
        throw std::runtime_error("Unknown exploration mode");
    }
}

/* Pareto Based Selection */
Action* Agent::pareto_selection(Actions& actions) {
    bool dom;
    Point pt_1, pt_2;
    vector<Action*> pareto;
    for (auto action_1 : actions.info) 
    {
        dom = false;
        pt_1 = rl.get_status(current_state, *action_1);
        for (auto action_2 : actions.info) 
        {
            if (action_1 == action_2) continue; // i.e. skip
            
            pt_2 = rl.get_status(current_state, *action_2); 
             if (dominates(&pt_2, &pt_1)) {                
                dom = true;
                break; // action_1 is dominated => no need to compare to other actions
             }          
        }      
        if (!dom) { pareto.push_back(action_1); }
    }

    if (pareto.empty()) {
        std::uniform_int_distribution<> unif(0, (int)actions.info.size() - 1);
        return actions.info[unif(generator)];
    }
   
    std::uniform_int_distribution<> unif(0, (int) pareto.size() - 1);
    return pareto[unif(generator)];
}

/* E-greedy approach */
Action* Agent::epsilon_greedy(Actions& actions) 
{
    Action *action;
    std::uniform_real_distribution<> distr(0, 1);
    float rv = (float) distr(generator);

    // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    // CHOOSE AN ACTION RANDOMLY
    // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if (rv < er) {
        std::uniform_int_distribution<> unif(0, (int) actions.info.size() - 1);
        int choice = unif(generator);
        action = actions.get(choice);
    }

    // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    // CHOOSE AN ACTION USING PAST EXPERIENCE
    // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    else {
        float score, best_score = -infinity;
        int a = 0, best_at = 0;
        for (auto _action : actions.info) {

            score = rl.get_Q(*current_state, *_action);
            if (score > best_score) { best_score = score; best_at = a; }
            a++;
        }        
        action = actions.get(best_at);        
    }    
    return action;
}

/* */
void Agent::reset() {
    rl.system.reset(); // Reset system to state_zero  
    
    if (previous_state == nullptr) previous_state = new SystemState(0);
    else previous_state->delete_records();

    if (current_state == nullptr) current_state = new SystemState(0); 

    current_state->copy(*rl.system.state_zero); // Make a copy of state_zero
    bool registered = rl.register_state(*current_state); 
    int c = 1;
}

/* Take an incremental step, i.e., choose an action, identify next time point, and transition system to a new state */
bool Agent::take_step() {       
    if(current_state == nullptr) throw std::runtime_error("Error. Current state must exist");
    previous_state->copy(*current_state); // Define the previous state as the current state

    Actions current_actions;
    rl.system.get_possible_actions(*current_state, current_actions); // Find possible actions
    current_action = select_action(current_actions);  // Choose an action
    rl.system.apply_action(*current_state, *current_action); // Update the system state
    current_reward = rl.system.compute_reward(*previous_state, *current_state, *current_action, rl.reward_fn);  

    rl.update_knowledge(*previous_state, *current_state, *current_action, current_reward, lr, df); 
    auto next_point = rl.get_next_time_point(*previous_state, *current_state, *current_action, current_reward, lr, df);

    return (next_point != nullopt); // Continuation flag
}

/* Learn from a simulation - update the Q table */
void Agent::learn_from(Actions& actions) {
    float reward;
    reset(); // Reset the system to "state_zero"
    current_state = rl.system.state_zero;
    for (auto action : actions.info) {
        previous_state->copy(*current_state); // Define the previous state as the current state
        rl.system.apply_action(*current_state, *action);
        reward = rl.system.compute_reward(*previous_state, *current_state, *action);
        auto time = rl.get_next_time_point(*previous_state, *current_state, *action, reward, lr, df);
    }
}


/*********************************************************/
/* ----------- REINFORCEMENT LEARNING CLASS ------------ */
/*********************************************************/

/* Define default behaviour
* 
Discount: Affects how much future rewards are taken into account
0 => Look for short term gains. Completely ignore future rewards, immediate rewards are more important
1 => Look for long term gains.

Learning Rate:
0 => Q-value is not updated / no learning 
1 => Ignore previous Q-value / Adopt the new estimate fully

Explore Rate:
1 => Generate random action
0 => Choose action using experience
*/

StateDetails::StateDetails(SystemState& _info):info(_info) {}

/* */
void StateDetails::initialise_arrays(int nb_action, bool stoch) {
    if (!stoch) {
        q.resize(nb_action, -100000); // -infinity);
    }
    else {
        mean.resize(nb_action, 0.0);
        var.resize(nb_action, 0.0);    
    }
    count.resize(nb_action, 0);
}

/* Set default hyper-parameters */
ReinfLearn::ReinfLearn(System& _system, bool _stoch) :system(_system), stoch(_stoch) {
    nb_episodes = 1000;
    mode = ExplorationMode::e_greedy;
    set_learning_rate(0.5f, 0.5f);
    set_explore_rate(0.5f, 0.5f);
    set_discount(0.9f, 0.9f);
    set_decay(DecayType::expon);
}

/* */
void ReinfLearn::set_decay(DecayType _decay) {
    decay = _decay;
    initialise_decay();
}

/* */
void ReinfLearn::initialise_decay() {
    if (decay == DecayType::linear) {
        lr_decay = (lr_I - lr_F) / nb_episodes;
        er_decay = (er_I - er_F) / nb_episodes;
        df_decay = (df_I - df_F) / nb_episodes;
    }
    else {
        lr_decay = (lr_I / lr_F - 1.0f) * (1.0f / nb_episodes);
        er_decay = (er_I / er_F - 1.0f) * (1.0f / nb_episodes);
        df_decay = (df_I / df_F - 1.0f) * (1.0f / nb_episodes);
        
    }
    cout << endl;
}

/* */
ReinfLearn::~ReinfLearn() {
    delete agent;
    for (auto action : best_actions)  delete action;
    cout << endl << "RL ALGORITHM OBJECT DESTROYED";
}

StateDetails* ReinfLearn::get_details(string key) {
    auto it = states.find(key);
    if (it != states.end()) return &(*it).second;
    else return nullptr;
}

/* Update centrally controlled Q-table */
void ReinfLearn::update_knowledge(SystemState& previous, SystemState& next, Action& action, 
    float reward, float learn, float discount) {
    bool registered  = register_state(next);
    record_transition(previous, next, action, reward);
    update_Q(previous, next, action, reward, learn, discount);
}

/* Extract status information about a specific action  */
Point ReinfLearn::get_status(SystemState* state, Action action) {
   pair<string, int> key = get_access(*state, action);
    StateDetails* details = get_details(key.first);
    int a = key.second;
    if (stoch)
        return Point{ details->mean[a], -details->var[a] };
    else
        return Point{ details->q[a], -(float) details->count[a] };
}

/* */
pair<string, int> ReinfLearn::get_access(SystemState& state, Action& action) {
    int a = system.get_index(action);
    string id = system.hash_state(state);
    return pair<string, int>(id, a);
}

/* Return a particular Q value */
float ReinfLearn::get_Q(SystemState& state, Action& action) {
    pair<string,int> key = get_access(state, action);
    StateDetails* details = get_details(key.first);
    int a = key.second;
    return (stoch) ? details->mean[a] : details->q[a];
}

/* Iterate through the edges of node state_id */
float ReinfLearn::get_max_Q(string state) {
    StateDetails* details = get_details(state);
    const auto& values = stoch ? details->mean : details->q;
    float max_Q = - infinity;
    for (float val : values) max_Q = std::fmax(max_Q, val);
    return max_Q;
}

/* Update centrally controlled Q-table */
/* The learning_rate and discount is from the agent calling this function */
void ReinfLearn::update_Q(SystemState& previous, SystemState& next, Action& action, 
    float reward, float rate, float discount) {

    int a = system.get_index(action);
    string s = system.hash_state(previous);
    string s_ = system.hash_state(next);
    float new_q = reward + discount * get_max_Q(s_);
    
    StateDetails* details = get_details(s);

    details->count[a]++;
    
    // DETERMINISTIC UPDATE:
    if (!this->stoch) details->q[a] = (1 - rate) * details->q[a] + rate * new_q;    
    // STOCHASTIC UPDATE:
    else { 
        float prev_mean = details->mean[a];
        SimTime delta = (new_q - prev_mean);
        details->mean[a] += delta / details->count[a];
        details->var[a] = ((details->count[a] - 1) * details->var[a]
            + delta * (new_q - details->mean[a])) / (details->count[a] - 1);
    }
}

void ReinfLearn::set_learning_rate(float lr_i, float lr_f) { lr_I = lr_i; lr_F = lr_f; }

void ReinfLearn::set_explore_rate(float er_i, float er_f) { er_I = er_i; er_F = er_f; }

void ReinfLearn::set_discount(float d_i, float d_f) { df_I = d_i; df_F = d_f; }

/*  */
optional<SimTime> ReinfLearn::get_next_time_point(SystemState& previous_state, SystemState& current_state, 
    Action& action, float reward, float learn, float discount) {
    bool exclude_current = false; // Exclude current decision point
    Actions possible_actions;     
    while (true) {
        
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // Determine the earliest possible future time at which actions can be taken:
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        auto next_point = system.get_next_decision_point(current_state, exclude_current);
        if (next_point != nullopt) {            
            system.transition(current_state, *next_point);// Perform state transition
            
            // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            // If current decision point is valid, register state,
            // record transition info and update Q valaues 
            // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            system.get_possible_actions(current_state, possible_actions); // Get actions achievable for the current state
            if(possible_actions.empty()) exclude_current = true; // Bypass current time point
            else {
                update_knowledge(previous_state, current_state, action, reward, learn, discount);
                return next_point; // Exit and return the next decision point
            }
        }
        else { // There is no future decision point
            
            current_state.is_terminal = true; 
            string hash_id = system.hash_state(current_state);
            if(terminal_states.find(hash_id) == terminal_states.end()) 
                terminal_states.insert(hash_id); // Record in separate list

            update_knowledge(previous_state, current_state, action, reward, learn, discount);
            return next_point;
        }
    }
}

/* Store state transition information */
void ReinfLearn::record_transition(SystemState& previous, SystemState& next, 
    Action action, float reward) {
    
    string s = system.hash_state(previous);
    string s_ = system.hash_state(next);

    StateDetails* details_s = get_details(s);
    StateDetails* details_s_ = get_details(s_);

    details_s_->depth = details_s->depth + 1;
    
    // Update the state transition graph (reverse)
    string hash_action = system.hash_action(action);
    EdgeInfo rev_edge(s, hash_action, reward); 
    details_s_->edges.insert(rev_edge);
}

/* If state not in Q then add it */
bool ReinfLearn::register_state(SystemState& state) {
    string s = system.hash_state(state);   
    if(!get_details(s)) {
        StateDetails details(state);
        details.initialise_arrays(system.number_of_actions(), stoch);
        states.emplace(s, details);
        return true;
    }
    else return false;
}

/* Take an action, identify the next decision point 
   after the action and transition system to the new state */
void ReinfLearn::teach_agent(int nb_episodes) {
    for (int i = 0; i < nb_episodes; i++) {
        episode = i;
        cout << endl << "Episode " << i;
        cout << "; #state=" << states.size();
        cout << "; #solutions=" << terminal_states.size();
        agent->reset();
        while (agent->take_step()) {}
        agent->update_parameters();
    }
}

/* Output Q results*/
void ReinfLearn::report_Q_table(string file) {   
    ofstream out(file);

    map<string, StateDetails, ChronOrder > sorted;
    for (auto &state: states) sorted.insert(state);

    int i = 0;
    for (auto& info : sorted) {
        int a = 0;
        out << endl << "[" << i << "] ";
        out << info.first.c_str();

        out << endl << " -> " << endl;
   
        if (stoch) {
            for (int z = 0; z < info.second.count.size(); z++)
                if (info.second.count[z] > 0) out << "(" << z << "/" << info.second.count[z] << "/" << info.second.mean[z] << ") ";
        }
        else
        {
            for (int z = 0; z < info.second.count.size(); z++)
                if (info.second.count[z] > 0) out << "(" << z << "/" << info.second.count[z] << "/" << info.second.q[z] << ") ";
        }

        out << endl;

        i++;
    }
    
    
    cout << "Done";
}

void ReinfLearn::report_terminal_states(string file) {
    ofstream out(file);
    string id;    
    for (auto state : terminal_states) {
        id = state.c_str();
        out << endl << id;        
    }

}

/* */
void ReinfLearn::create_agent() {
    agent = new Agent(*this, mode, decay);

    agent->lr = agent->lr_I = lr_I;
    agent->lr_decay = lr_decay;

    agent->er = agent->er_I = er_I;
    agent->er_decay = er_decay;

    agent->df = agent->df_I = df_I;
    agent->df_decay = df_decay;
}
   
/* */
void ReinfLearn::report(ostream &out) {
    out << endl << "#Episodes: " << nb_episodes;
    out << endl << "#States = " << states.size();
    out << endl << "#TerminalStates = " << terminal_states.size();
    out << endl << "Learning rate: " << lr_I << "->" << lr_F;
    out << endl << "Exploration rate: " << er_I << "->" << er_F;
    out << endl << "Discount: " << df_I << "->" << df_F;
    out << endl << "Best score: " << best_score;
    out << endl << "Wall time: " << wall_time;
   
    for (auto& action : best_actions) 
        out << endl << system.hash_action(*action)<<",";
}

/* Reporting the state transition graph */
void ReinfLearn::report_transition_graph(string file) {
    ofstream out(file);
    int edges = 0, count = 0;
    out << "#Nodes = " << states.size();
    for (auto& state : states) {
        count++;
        float per = float(count) / states.size();
        cout << endl << count << " -> " << per <<"%";
        out << endl << state.first.c_str();
        out << "#Edges=" << state.second.edges.size();
        edges += (int) state.second.edges.size();
        out << ", Depth=" << state.second.depth;        
    }
    out << endl << "#Edges = " << edges;
}

/* */
void ReinfLearn::run() {
    create_agent(); 
    start = clock();
    wall_start = omp_get_wtime();
    teach_agent(nb_episodes);
    end = clock();
    runtime = (int)((end - start) / CLOCKS_PER_SEC);
    
    wall_end = omp_get_wtime();
    wall_time = wall_end - wall_start;
    
    get_best_solution();    
         
}

/* */
void ReinfLearn::retrieve_prior_actions(string key, vector<string>& actions) {
    StateDetails* details = get_details(key);
    if (details->edges.size() > 0) {
        auto it = details->edges.begin(); // (*it) is a tuple
        actions.push_back(get<1>(*it)); // Record action
        retrieve_prior_actions(get<0>(*it), actions); // Backtrack up the tree to previous state
    }
    else {
        std::reverse(actions.begin(), actions.end()); // Reverse the actions
    }
}

void ReinfLearn::delete_actions(vector<Action*>& actions) { 
    for (auto& action : actions) delete action;
}

/* Convert list of strings to a list of Actions */
vector<Action*> ReinfLearn::convert(vector<string>& actions_code) {
     vector<Action*> actions;
     for (string code : actions_code) {
        int a = system.find_action(code);
        Action* action = system.get_action(a);
        actions.push_back(action);
     }
     return actions;
}

/* Extract the best course of action from the state transition tree */
void ReinfLearn::get_best_solution() {
    best_score = 1E8;
    best_actions.clear();
    float score;

    for (auto state : terminal_states) {
        vector<string> actions_string;
        retrieve_prior_actions(state, actions_string);
        vector<Action*> actions = convert(actions_string);
        score = system.evaluate_actions(actions, stoch);
        if (score < best_score) {
            delete_actions(best_actions); 
            best_actions = actions;
            best_score = score;
        }
        else delete_actions(actions); 
    }
    cout << endl << "Best Score = "<<best_score;
}

/* Experimental. Does not find best solution */
void ReinfLearn::extract_optimal_policy() {
    system.reset(); // Reset system to state_zero    
    SystemState* state = system.state_zero;
    Action *action;
    Actions actions;
    int iter = 0;
    cout << endl << "Best Policy: ";
    while(!system.is_terminal_state(*state))
    {      
        action = get_best_action(*state);
        system.report_action(cout, *action);
        cout << "@ t= " << state->time << "; Completes @ t= " << state->time + 0;
        system.apply_action(*state, *action);
        
        bool exclude_current = false;
        while (true) {
            auto next_point = system.get_next_decision_point(*state, exclude_current);
            if (next_point == nullopt)  break;            
            system.transition(*state, *next_point);
            system.get_possible_actions(*state, actions);
            if (actions.size() > 0) break;
            exclude_current = true;
        }              
        iter++;
    } 
    cout << endl << "Final time = " << state->time;
}

/* Perform a simulation from a given system state */
void ReinfLearn::simulate_from(SystemState& state, bool log) {
    system.simulate_from(state, log);
}

void ReinfLearn::get_memory() {
    cout << endl << "StateDetails: ";
    get_mem_used(states);
}

/*********************************************************/
/* ------------------- MEMORY USAGE -------------------- */
/*********************************************************/

size_t get_mem_used(const unordered_map<string, StateDetails> &states) {
    size_t total = sizeof(states);
    size_t tot_arr = 0;
    size_t tot_edges = 0;
    size_t tot_states = 0;
    for (const auto& [key, details] : states) {
        total += sizeof(key);    // string object overhead
        total += key.capacity(); // string contents (char array)
        total += sizeof(details);   // vector object overhead

        tot_arr += 3 * details.q.capacity() * sizeof(float);
        tot_arr += details.count.capacity() * sizeof(int);
        
        tot_edges += sizeof(details.edges);
        tot_edges += details.edges.size() * sizeof(std::tuple<string, string, float>);

        tot_states += get_mem_used(details.info); // SystemState
    }
    total += tot_arr;
    total += tot_edges;
    total += tot_states;
    cout << endl << "Tot Arr = " << to_gigabytes(tot_arr) << "GB";
    cout << endl << "Tot Edges = " << to_gigabytes(tot_edges) << "GB";
    cout << endl << "Tot States = " << to_gigabytes(tot_states) << "GB";
    cout << endl << "Total = " << to_gigabytes(total) << "GB";
    return total;
}



