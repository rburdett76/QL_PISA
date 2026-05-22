#pragma once

/*********************************************************/
/* -------------------- LIBRARIES  --------------------- */
/*********************************************************/

#include <map>
#include <omp.h>        // OpenMP parallel processing
#include "simulator.h"
#include <unordered_set>
#include <thread>
#include <chrono>


namespace FlexJobShop {
     
    // NOTE: EventTypes = {UND, ARRIVAL, COMPLETION, COMMENCEMENT}
    // NOTE: ObjStates = {UND, PENDING, IN_PROGRESS, COMPLETE, IDLE, BUSY}

    /*********************************************************/
    /* ----------------- PRE-DEFINITIONS ------------------- */
    /*********************************************************/

    class Activity;
    class Job;
    class Machine;
    class Dispatcher;
    class JobShop;

    /*********************************************************/
    /* --------------------- FUNCTIONS --------------------- */
    /*********************************************************/
 
    SimTime choose_pt(int type);
    vector<Activity*> extract_queue(queue<Activity*> queue, bool random = false);

    bool is_machine(SimObject* obj, Machine& machines);
    bool is_job(SimObject* obj, Job& job);
    bool is_activity(SimObject* obj, Activity& activity);

    float round2dp(float num);
    string rounded_string(float num);

    bool is_complete(ObjState _state);
    bool not_complete(ObjState _state);
    bool is_pending(ObjState _state);
    bool in_progress(ObjState _state);
    bool is_idle(ObjState _state);
    bool is_busy(ObjState _state);

    /*********************************************************/
    /* --------------------- TEMPLATE ---------------------- */
    /*********************************************************/

    /* Convert string to type T */
    template <class T>
    T parse_string(string time_str) {
        if constexpr (std::is_same_v<T, int>)
            return std::stoi(time_str);
        else if constexpr (std::is_same_v<T, float>)
            return std::stof(time_str);
        else if constexpr (std::is_same_v<T, float>)
            return round2dp(std::stod(time_str));
        else throw;
    }

    /*********************************************************/
    /* ------------------ RESULTS CLASS -------------------- */
    /*********************************************************/

    class Metrics {
    public:
        /* Attribute */
        SimTime makespan; // expected
        SimTime flowtime; // expected
        SimTime stdev_makespan, stdev_flowtime;
        int nb_scen = 1;
        SimTime (Metrics::*score)();  // Function pointer

        /* Function */
        Metrics();
        ~Metrics() {}
        void copy(Metrics* metrics) { makespan = metrics->makespan; flowtime = metrics->flowtime; }
        SimTime get_cmax() { return makespan;  } // KPI 1
        SimTime get_ftime() { return flowtime;  } // KPI 2
    };
    
    /*********************************************************/
    /* ----------------- DERIVED CLASS --------------------- */
    /*********************************************************/

    class Job : public SimObject {
    public:
        /* Attribute */
        int num;
        string descr;
        JobShop* shop;
        vector<Activity*> activities;
        SimTime rlt; // Release time
        Activity* current; // Current activity to be processed

        /* Function */
        Job(string _descr, int _num, Sim& _sim);
        ~Job();
        void add_activity(Activity& _activity);
        void log_details(ostream& os);
        void set_current(Activity* activity);
        Activity* first();
        Activity* last();
        Activity* succ(Activity* activity);
        Activity* pred(Activity* activity);
        SimCoroutine run() override;
    };

    /*********************************************************/
    /* ---------------------- CLASS ------------------------ */
    /*********************************************************/

    enum class Distribution { fixed, uniform, normal, log_normal, triangular };

    class Parameter {
    public:
        // Requires an externallly defined generator => std::mt19937(seed);

        /* Attribute */
        vector<float> control; // Characteristics describing spread and density
        Distribution distr;
       
        /* Assumptions:
            Normal, Log_Normal: param[0] => mean, param[1] => stdev
            Uniform: param[0] => lower, param[1] => upper
            Triangular: param[0] => mode, param[1] => lower, param[2] => upper
            Fixed: param[0] => fixed value
        */

        /* Function */
        Parameter(Distribution distr, vector<float> _control);
        Parameter(); // Default
        template <typename T> T sample();
        template <typename T> T mean();
        template <typename T> void show_details(ostream& os);

    };

    /*********************************************************/
    /* ---------------------- CLASS ------------------------ */
    /*********************************************************/

    class Activity : public SimObject {
    public:      
        /* Attribute */
        int id; // Unique id
        int num;// Index within job
        Job& job;
        SimTime start, end;
        Parameter* selected_pt;
        vector<Machine*> options;
        std::unordered_map<std::string, Parameter*> pts; // Fixed or stochastic processing times 
       
        Machine* machine;

        /* Function */
        Activity(string _descr, Sim& _sim, Job& _job, int _num); 
        ~Activity();
        void add_option(Machine* _mach, Parameter* pt);
        void log_details(ostream& os);
       
        SimTime get_remain(SimTime t);
        void assign_machine(Machine* mach);
        SimTime get_pt(Machine* _machine, bool sample=true);
        Activity* succ();
        Activity* pred();
        SimCoroutine run() override;
    };

    /*********************************************************/
    /* ----------------- DERIVED CLASS --------------------- */
    /*********************************************************/

    class Machine : public SimObject {
    public:
        /* Attribute */
        string descr;
        int num; // Index within JobShop::machines
        JobShop* shop;

        /* Function */
        Machine(string _descr, Sim& _sim);
        SimCoroutine run() override;
    };

    /*********************************************************/
    /* ----------------- DERIVED CLASS --------------------- */
    /*********************************************************/

    class Dispatcher : public SimObject {
    public:
        /* Attributes */
        queue<Activity*> ready_to_process;
        JobShop* shop;
        bool random_choice;

        /* Function */
        Dispatcher(std::string _descr, Sim& _sim);
        ~Dispatcher() {}
        SimCoroutine run() override;
        bool is_ready();
        void dequeue_activity(Activity* activity);
        void enqueue_activity(Activity* act);
        Machine* choose_machine(Activity* activity);
        void process_activity(Activity* activity);
        void process_ready_activity();
        void show_ready(ostream &os);
        void clear_queue();
    };


    /*********************************************************/
    /* ----------------- DERIVED CLASS --------------------- */
    /*********************************************************/

    // The (start, end) time for each activity and the index of the assigned machine
    typedef std::unordered_map<std::string, tuple<SimTime, SimTime, int> > Schedule; 

    // A vector for each machine
    typedef std::unordered_map<std::string, vector<Activity*> > MachineSequences;
  
    // An activity to machine assignment record
    typedef pair<Activity*, Machine*> Assignment;

    class JobShop : public System {
    public:
        using PriorityOrder = vector<Assignment>; 
       
        /* Attributes */
        vector<Job*> jobs;
        vector<Machine*> machines;
        vector<Activity*> activities;
        Dispatcher* dispatcher;
        vector<Assignment*> feasible_assignments; 
        std::unordered_map<string, int> assignment_index;
        SimTime cmax;

        /* Function */

        /// Actions & Reinf. Learning 
        void apply_action(SystemState& state, Action& action) override;
        void get_possible_actions(SystemState& state, Actions &actions) override;
        int hash_assignment(Activity* _activity, Machine* _machine);
        string hash_action(Action& action) override;
        Action* unhash_action(string code) override;
        int get_index(Action& action) override;
        void define_action_space();
        Action* get_action(int a) override;
        int find_action(string info) override;
        optional<SimTime> get_next_decision_point(SystemState& state, bool exclude_current=false) override;
        void transition(SystemState& state, SimTime t) override;
        int number_of_actions() override;
        void report_assignments(ostream& os);
        void report_action(ostream &os, Action &action) override;
        void record_assignment(SimTime t, Activity* activity, Machine* machine);
        void extract_historical_actions(Actions& actions) override;
        float compute_reward(SystemState& previous_state, SystemState& next_state, Action action, int option=1) override;
        float reward_function_1(SystemState& previous_state, SystemState& next_state, Action action);
        float reward_function_2(SystemState& previous_state, SystemState& next_state, Action action);
        float reward_function_3(SystemState& previous_state, SystemState& next_state, Action action);
        int compute_number_completed(SystemState& state, float &ratio);
        float compute_cmax(SystemState& state);
        void get_idle_time(SystemState& state);

        /// General
        JobShop(Sim& _sim);
        ~JobShop();
        void schedule_first_activity(Job *job);
        void simulate(bool log = false);
        float evaluate_actions(vector<Action*>& actions, bool stoch) override;
        void evaluate_schedule(Schedule& schedule, Metrics &metrics);
        void evaluate(PriorityOrder& order, Metrics& metrics, bool stoch);
        void evaluate_deter(PriorityOrder& order, Metrics& metrics);
        void evaluate_stoch(PriorityOrder& order, Metrics& metrics, bool par_eval);

        void evaluate_expected_performance(PriorityOrder& order, Metrics& metrics, int nb_scen = 1);
        void evaluate_expected_performance_parallel(PriorityOrder& order, Metrics& metrics, int nb_scen = 1);
        void evaluate_expected_performance_stable(PriorityOrder& order, Metrics& metrics, float tol);
        int find_activity(PriorityOrder& order, Activity* activity);
        void load_order(string filename, PriorityOrder &order);

        /// Logging
        void log_gantt(Schedule& schedule, ostream& os);
        void log_schedule(Schedule& schedule, ostream& os);
        void log_sequences(MachineSequences& sequences, ostream& os);
        void log_sequence(vector<Activity*>& sequence, ostream& os);
        void log_ordering(PriorityOrder &order, ostream& os);
     
        /// Priority Orderings, Schedules
        void extract_priority_order(PriorityOrder &order);
        void get_priority_order(vector<Action*>& actions, PriorityOrder &order);
        MachineSequences* extract_sequences(PriorityOrder& order);        
        Schedule* build_schedule(PriorityOrder &_order, bool sample);
        Schedule* build_schedule_reverse(PriorityOrder& _order, SimTime t, bool sample);
        void fix_ordering(PriorityOrder& _order);
        vector<Activity*> get_critical_activities(PriorityOrder& _order);
        void copy_order(PriorityOrder& order, PriorityOrder &copy);

        /// Data 
        void load_instance(string name);
        void load_stoch_instance(string name);
        void customize_instance(string name);
        void save_instance(string name);
        void add_machine(Machine* mach);
        void add_job(Job* job);
        void create_machines(int m);
        void create_jobs(int n);
        void define_activity(int job_id, int act_id, vector<pair<int, Parameter*> > &cand);
        void load_schedule();

        /// Access 
        Activity* get_activity(string name);
        Machine* get_machine(string name);
        Job* get_job(string name);
        bool is_job_name(string name);
        bool is_activity_name(string name);
    
        /// State
        SystemState* create_initial_state() override;
        void update(SystemState& state);
        void get_states();
        list<SimTime>* extract_time_points();
        SystemState* extract_state(PriorityOrder& order);
        SystemState* extract_state(SimTime t) override;
        SimTime extract_time(string code) override;
        void restore_state(SystemState& _state) override;
        string hash_state(SystemState& _state) override;
        SystemState* unhash_state(string code) override;
        SystemState* interpolate_state(SimTime t, SystemState* nearest) override;
        void reset() override; 
        bool is_terminal_state(SystemState& state) override;
    };


    /*********************************************************/
    /* ----------------- INTENSIFIED SA -------------------- */
    /*********************************************************/
  
    class Solution {
    public:
        Solution(JobShop::PriorityOrder& _order, Metrics& _metrics);
        ~Solution(); 
        JobShop::PriorityOrder order; 
        Metrics metrics;
    };

    class ISa {
    public:
        std::unordered_map<string, Solution*> solution_archive; // NEW IDEA

        /* Attributes */
        int id;
        JobShop& shop;
        bool terminate;
        bool improved_best;
        float t, rate;
        int runtime;
        float tI = 10.0f; 
        float tF = 0.001f;
        int step, no_impr;
        int sign = 1;
        int temp_steps = 50; 
        int max_iter = 5000;
        int accept;
        int max_no_impr = 3; 
        Solution *current, *best;
        clock_t start, end;  
        double wall_start, wall_end, wall_time;
        ofstream out;
     
        bool stoch, par_eval;

        /* Function */
        ISa(int id, JobShop &_shop, Solution* starting, string outfile, bool stoch);
        ~ISa();
        void copy_solution(Solution& solution, Solution &copy);
        void prepare();
        void handle_non_improvement(); 
        bool accept_change(float before, float after);
        void restore_best();
        SimTime evaluate(Solution *solution);        
        void log_solution(Solution *solution, ostream &os, bool sample);        
        void update_best(Solution* solution);
        void evaluate_state_changes();
        bool frozen();
        void revise_temperature_linear() { t -= rate;  step++; }
        void revise_temperature_geometric() { t = t * rate; step++;  }
        void iterate();
        void report_progress();
        void finalise();
        void run();
        
        ///
        void local_search(Solution* solution, bool all);
        void local_search_shift(Solution* solution, int a);
        void local_search_shift(Solution* solution);
        void local_search_exchange(Solution* solution);
        void local_search_machine(Solution* solution);
        void local_search_machine(Solution* solution, int a);
        void perturb_solution(Solution* solution);
        void perturb_shift(Solution* solution, bool crit=false);
        void perturb_shift_advanced(Solution* solution, bool crit=false);
        void perturb_assignment(Solution* solution, bool crit=false);
        void perturb_block(Solution* solution);
        void improve(Solution* solution);
        void mutate_solution(Solution* solution);
        void shift(int a, int a_, JobShop::PriorityOrder &order); 
                
    };

    /*********************************************************/
    /* -------------- PARALLEL INTENSIFIED SA -------------- */
    /*********************************************************/

    class PISA {
    public:
        /* Attributes */
        int nbsa, best_at;
        int runtime;
        vector<ISa*> solvers;
        
        JobShop& shop;
        clock_t start, end;
        double wall_start, wall_end, wall_time;
        bool stoch;
        bool par_eval;

        /* Function */
        PISA(JobShop &_shop, int _nbsa, bool _stoch, bool _par_eval);
        ~PISA();
        void run();
        void clear();
        void share_best();
        int get_best();
        bool has_converged();
        void report_progress();
        void log_solution(string file, bool sample);
    };
}