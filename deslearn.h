#pragma once

/*********************************************************/
/* -------------------- LIBRARIES  --------------------- */
/*********************************************************/

#include <map>
#include <omp.h>        // OpenMP parallel processing
#include "simulator.h"

/*********************************************************/
/* -------------------- DEFINITIONS -------------------- */
/*********************************************************/

using namespace std;

typedef vector<float> Point;

enum class ExplorationMode { e_greedy, pareto };
enum class DecayType { linear, expon };


/*********************************************************/
/* --------------- FORWARD DECLARATRIONS --------------- */
/*********************************************************/

class ReinfLearn;
class Agent;
class StateDetails;

/*********************************************************/
/* --------- REINFORCEMENT LEARNING AGENT CLASS -------- */
/*********************************************************/

class Agent {
public:
	using UpdateFunction = void (Agent::*)();

	/* Attributes */
	float lr,lr_I,lr_decay;  // Learning rate
	float er,er_I,er_decay;  // Exploration rate
	float df,df_I,df_decay;  // Discount factor
	float current_reward = 0;
	
	ReinfLearn& rl;
	SystemState* current_state, *previous_state;
	Action* current_action;
	ExplorationMode mode;
	DecayType decay;
	UpdateFunction update_fn;
	
	/* Functions */
	Agent(ReinfLearn &_rl, ExplorationMode _mode, DecayType _decay_mode);
	~Agent();
	bool take_step();	
	void update_parameters_linear();
	void update_parameters_expon();
	void update_parameters();
	Action* select_action(Actions& actions);
	Action* epsilon_greedy(Actions& actions);
	Action* pareto_selection(Actions& actions);
	void learn_from(Actions& actions);	
	void reset();
};

/*********************************************************/
/* ---------------- COMPARISON CLASS ------------------- */
/*********************************************************/

// Each string represents a hashed system state
// Ordering is based upon the state time, that is placed 
// at the start of each string
struct ChronOrder {
	bool operator()(const std::string& a, const std::string& b) const {		
		vector<string> sub_str_a = split_string(a, ',');
		vector<string> sub_str_b = split_string(b, ',');
		SimTime t_a = (SimTime) atoi(sub_str_a[0].c_str());
		SimTime t_b = (SimTime) atoi(sub_str_b[0].c_str());
		if (t_a != t_b) return (t_a < t_b);
		else return (a < b);
	}
};

// Custom comparator for a <state, action, reward> tuple
struct compare_info {

	bool operator()(const tuple<string, string, float>& p1, const tuple < string, string, float>& p2) const {
		// First, compare the first element of the pair
		if (get<0>(p1) != get<0>(p2)) {
			return get<0>(p1) < get<0>(p2);
		}
		// If the first elements are the same, compare the second element of the pair
		return get<1>(p1) < get<1>(p2);

	}
};


/*********************************************************/
/* ----------- REINFORCEMENT LEARNING CLASS ------------ */
/*********************************************************/

typedef std::tuple<string, string, float> EdgeInfo; // A (state, action, reward) tuple
typedef set<EdgeInfo, compare_info> Edges; // State transition graph edges

class StateDetails {
public:
	/* Attributes */
	vector<float> q, mean, var; // QTable. One element for each action
	vector<int> count; // QTable. How many times each action has been taken
	SystemState &info; // The specifics of the current state
	Edges edges; // State transition tree - connections to other states 
	int depth; // State transition tree - depth within the tree

	/* Functions */
	StateDetails(SystemState &info);
	void initialise_arrays(int nb_action, bool stoch);
};

class ReinfLearn {
public:
	/* Attributes */
	Agent* agent;
	System& system;
	set<string> terminal_states;
	unordered_map<string, StateDetails> states;

	vector<Action*> best_actions;
	SimTime best_score = 1E8;	
	clock_t start, end;
	double wall_start, wall_end, wall_time;
	int runtime;
	bool stoch;
	float lr_I, lr_F, lr_decay;
	float er_I, er_F, er_decay;
	float df_I, df_F, df_decay;
	int episode, nb_episodes, nb_passes;
	int reward_fn = 2;
	ExplorationMode mode;
	DecayType decay;
	
	void get_memory();
	ReinfLearn(System& _system, bool stoch);
	~ReinfLearn();
	StateDetails* get_details(string key);
	void update_knowledge(SystemState& previous_state, SystemState& current_state, Action& action, float reward, float learn, float discount);
	optional<SimTime> get_next_time_point(SystemState& previous_state, SystemState& current_state, Action& action, float reward, float learn, float discount);
	void set_learning_rate(float lr_i, float lr_f);
	void set_explore_rate(float er_i, float er_f);
	void set_discount(float d_i, float d_f);
	void initialise_decay();
	void set_decay(DecayType type);
	void run();	
	void teach_agent(int nb_episodes);
	void create_agent();
	
	pair<string, int> get_access(SystemState& state, Action& action);
	Point get_status(SystemState* state, Action action);
	Action* get_best_action(SystemState &state);
	
	float get_Q(SystemState& state, Action& action);
	float get_max_Q(string state_id);
	bool register_state(SystemState& state);
	void report_Q_table(string file);
	void report_terminal_states(string file);
	void get_best_solution();
	void extract_optimal_policy();
	void record_transition(SystemState& previous_state, SystemState& next_state, Action action, float reward);
	void update_Q(SystemState& previous_state, SystemState& current_state, Action& action,
		float reward, float rate, float discount);
	void analyse();
	void retrieve_prior_actions(string id, vector<string>& actions);
	void report_transition_graph(string file);
	void report(ostream &os);
	vector<Action*> convert(vector<string>& actions_id);
	void delete_actions(vector<Action*>& actions);
	void simulate_from(SystemState& state, bool log = false);
	
};

/*********************************************************/
/* ------------------- MEMORY USAGE -------------------- */
/*********************************************************/

size_t get_mem_used(const unordered_map<string, StateDetails> &states);



