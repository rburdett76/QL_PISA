#include "simulator.h"

/* String handling */
vector<string> split_string(const string& str, char delimiter) {    
    vector<string> sub_str;
    std::stringstream stream(str);
    string _str;
    while (getline(stream, _str, delimiter)) 
        sub_str.push_back(_str);
    return sub_str;
}

/*********************************************************/
/* --------------- COROUTINE CLASS --------------------- */
/*********************************************************/

// See header

/*********************************************************/
/* --------------- COROUTINE PROMISE CLASS ------------- */
/*********************************************************/

void SimPromise::set_object(SimObject& _obj) { ptr_obj = &_obj; }  

suspend_always SimPromise::initial_suspend() { return {}; }

suspend_always SimPromise::final_suspend() noexcept { return {}; }

void SimPromise::unhandled_exception() {}

// Creates new coroutine object. Initialize a handle to the coroutine's state.
SimCoroutine SimPromise::get_return_object() {
    coroutine_handle<SimPromise> handle = coroutine_handle<SimPromise>::from_promise(*this);
    return SimCoroutine{ handle };
}

/*********************************************************/
/*------------------- SIM EVENT CLASS ------------------ */
/*********************************************************/

SimEvent::SimEvent(Sim *_sim, EventType _type, SimObject* _obj)
    :sim(_sim), type(_type), obj(_obj) {
    id = sim->get_event_id();
    set_state(EventState::PENDING);
}

SimEvent::~SimEvent() {}

void SimEvent::set_state(EventState _state) { state = _state; }
  
void SimEvent::set_type(EventType _type) { type = _type; }

void SimEvent::log(ostream& os) const {
    if (obj != nullptr) {
        std::string text = "EVENT<" + type + "::" + obj->descr + ">";
        // HPC dislikes: string text = std::format("EVENT<{}::{}>", type, obj->descr);
        os << endl << text;
    }
}

bool SimEvent::is_pending() const { return (state == EventState::PENDING); }
bool SimEvent::is_triggered() const { return (state == EventState::TRIGGERED); }
bool SimEvent::is_processed() const { return (state == EventState::PROCESSED); }
bool SimEvent::is_aborted() const { return (state == EventState::ABORTED); }

// Add the resume method of a process as an handler of the event
// If the event is already triggered or aborted, nothing is done. 
bool SimEvent::add_handler(SimObject *_handler) {
    if (is_triggered()) return false; // Do nothing

    if (is_pending()) handler = _handler; // handlers.push_back(handler);
    return true;
}

// Process the event.
void SimEvent::process() {
    if (is_aborted() or is_processed()) return; // Do nothing

    if(handler != nullptr) handler->resume();

    set_state(EventState::PROCESSED); // Revise the event state
}

// Abort the event
bool SimEvent::abort() {
    if (!is_pending()) return false; // Do nothing
    
    set_state(EventState::ABORTED); // Change event state
    return true;
}

/*********************************************************/
/*--------------- SIM QUEUED EVENT CLASS --------------- */
/*********************************************************/

SimQueuedEvent::SimQueuedEvent(Sim* _sim,  EventType _type, SimObject* _obj, SimTime _time, int _priority)
    : SimEvent(_sim, _type, _obj), time(_time), priority(_priority) {}

// Trigger the scheduled event
bool SimQueuedEvent::trigger()
{
    if (!is_pending()) return false;

    if (time == sim->now()) set_state(EventState::TRIGGERED); // Change state from "PENDING"
    sim->queue_event(this); // Queue this event
    return true;
}

// Logging
void SimQueuedEvent::log(ostream& os) const {
    if (obj != nullptr) //  Guard statements
    {
        std::string text = "[t=" + std::to_string(time) + "]. EVENT<" + type + "::" + obj->descr + ">";        
        os << endl << text;
    }
}

/*********************************************************/
/*------------ SIM CONDITIONAL EVENT CLASS ------------- */
/*********************************************************/

SimCondEvent::SimCondEvent(Sim* _sim, EventType _type, SimObject* _obj, SimObject* _handler)
    :SimEvent(_sim, _type, _obj), time_met(-1) { add_handler(_handler); }

/*********************************************************/
/*----------------- SIM CONDITION CLASS ---------------- */
/*********************************************************/

SimCondition& await_condition(SimCondition& condition) { return condition; }

std::suspend_always suspend_execution() { return std::suspend_always{}; }

SimCondition::SimCondition(Sim& _sim, ConditionFunc _func, bool _delete_after_trigger)
    : sim(_sim), func(_func), delete_after_trigger(_delete_after_trigger) {
    sim.add_condition(this);
}

bool SimCondition::is_met() { return func(); }

// Trigger a waiting coroutine
bool SimCondition::trigger() {
    if (is_met()) { // Triggering condition is met
        if (handle) handle.resume();// Resume the coroutine that is waiting
        return true;
    }  
    return false;
}

// Checks whether the coroutine should continue immediately or suspend.
bool SimCondition::await_ready() const { return func(); }

// Activated when co_await is called to pause the coroutine
void SimCondition::await_suspend(coroutine_handle<SimPromise> _handle) { handle = _handle; }

// Called when the coroutine resumes, after the awaited operation is completed.
void SimCondition::await_resume() {}

/*********************************************************/
/*----------------------- CLASS ------------------------ */
/*********************************************************/

Sim::Sim(int _id) : time_now(0), max_time(infinity), id(_id) { 
    next_event = nullptr; // Define no current event
    next_event_id = 0;
    system = nullptr;
}

Sim::~Sim() {
    // Note: SimObjects are created outside the Sim and ae not deleted here!
    
    for (auto event : cond_events) delete event;
    for (auto* condition : conditions) delete condition;
    
    delete_event_queue();
}

void Sim::set_now(SimTime t) { time_now = t; }

SimTime Sim::now() { return time_now; }

int Sim::get_event_id() { return next_event_id++; }// Return current value and then increment

void Sim::set_max_time(SimTime _max_time) { max_time = _max_time; }

void Sim::queue_event(SimQueuedEvent *ev) { event_queue.push(ev); }

void Sim::dequeue_next_event() { event_queue.pop(); }

void Sim::log_event(ostream& os, SimQueuedEvent& event) { event.log(os); }

bool Sim::event_queue_empty() { return (event_queue.empty()); }

void Sim::record_to_event_log(ostream &os, string info) { os << endl << info; }

void Sim::delete_event_queue() {
    while (!event_queue.empty()) {
        SimQueuedEvent* event = event_queue.top();
        event_queue.pop();
        delete event; 
    }
}

void Sim::schedule_event(SimTime t, EventType type, SimObject* ref, SimObject* handler, int priority) {
    SimQueuedEvent* event = new SimQueuedEvent(this, type, ref, t, priority);
    event->add_handler(handler);
    event->trigger();
}

// Simplification
void Sim::schedule_event(SimTime t, SimObject* handler, int priority) {
    schedule_event(t, nullptr, handler, handler, priority);
}

SimTime* Sim::peak_next_time() {
    return get_next_event() ? new SimTime(get_next_event()->time) : nullptr;
}

// This function will only identify queued_events;
// Conditional events are invisible until they are triggered.
SimQueuedEvent* Sim::get_next_event() {
    return event_queue.empty() ? nullptr : event_queue.top();
}

void Sim::display_queued_events(ostream &os) {
    priority_queue<SimQueuedEvent*, vector<SimQueuedEvent*>, CompareSimQueuedEvent > copy_events;
    while (!event_queue.empty())
    {
        SimQueuedEvent* event = get_next_event();
        if (next_event) {
            os << endl << "Event: " << next_event->obj->descr;
            dequeue_next_event();
            copy_events.push(next_event);
        }
    }
    event_queue = copy_events;  // Reinstate events queue       
}

// Run the simulation until no scheduled events are left 
void Sim::run() { while (step()) {} }

bool Sim::advance_to(SimQueuedEvent &event) {
    while (event.is_pending() and !event_queue_empty()) step();
    return event.is_triggered();
 }

void Sim::advance_by(SimTime dur) {
    SimTime target = time_now + dur;
    while (!event_queue_empty()){
        SimTime next_time = *peak_next_time();
        if (next_time <= target) step(); 
        else break;
    }
    time_now = target;
}

// Check whether conditional events occur
void Sim::process_cond_events() { 

   for (auto event : cond_events)
       event->trigger();
   
   for (auto condition : conditions)
       condition->trigger();
  
}

void Sim::add(SimObject* _obj) { obj.push_back(_obj); }
void Sim::add_cond_event(SimCondEvent *event) { cond_events.push_back(event); }
void Sim::add_condition(SimCondition* condition) { conditions.push_back(condition); }

void Sim::record_system_state() {
    SystemState* sys_state = system->extract_state(time_now);
    system->history.record_state(sys_state); // Store current system state
}

// Activities during current simulation step 
bool Sim::step() {
    count++;
    if (event_queue_empty()) {
		// Attempt conditional events before giving up (this avoids potential 
		// issues of early termination at the very start of a simulation run)
        process_cond_events();  
        if (event_queue_empty())
            return false; // Do nothing
    }
    
    // ____________________________________________________
    // HANDLE SCHEDULED EVENTS
    // ----------------------------------------------------
    next_event = get_next_event(); // Extract next event from the event queue
    time_now = next_event->time; // Set current time as time of the event 

    if (time_now > max_time) { time_now = max_time; return false; }

    next_event->process(); // Process the event
    dequeue_next_event(); // Remove event from the queue
    delete next_event;
    next_event = nullptr;
    
    // ___________________________________________________
    // PROCESS TRIGGERED CONDITIONAL EVENTS 
    // ---------------------------------------------------

    process_cond_events(); 
    
    // ___________________________________________________
    // STATE RECORDING
    // ---------------------------------------------------
    
    record_system_state();
    
    // __________________________________________________
    return true;
}


/*********************************************************/
/* ----------------- SIMOBJECT CLASS ------------------- */
/*********************************************************/

SimObject::SimObject(string _descr, Sim& _sim)
    :sim(_sim), descr(_descr) {
    sim.add(this); 
}

// Copy constructor — deep copy of state
SimObject::SimObject(const SimObject& other): descr(other.descr), sim(other.sim) {
    //state.set(other.state);
}

// Assignment operator
SimObject& SimObject::operator=(const SimObject& other) {
    if (this != &other) {
        descr = other.descr;
        //state.set(other.state);
    }
    return *this;
}

void SimObject::activate() {  
    coroutine = run();
    handle = coroutine->get_handle();
    
    handle.promise().set_object(*this); // NEW

    // Note: This cannot be done in the constructor
    // and must be done before the coroutine is started!
    
    resume(); // Method to activate coroutine
}

void SimObject::resume() {
    if (!handle || handle.done()) {
        throw std::runtime_error("Coroutine handle is not valid or already done.");
    }
    handle.resume();  // Resume coroutine
}

void SimObject::set_state(ObjState _state) { state = _state; }

std::suspend_always SimObject::delay(SimTime duration) {
    sim.schedule_event(sim.time_now + duration, this);
    return suspend_execution();
}

std::suspend_always SimObject::sleep() {
    assert(!asleep);
    asleep = true;
    return suspend_execution();
}

void SimObject::wakeup() {
    if (!asleep) return;
    asleep = false;
    resume();
}

SimCondition& SimObject::wait_until(SimCondition::ConditionFunc func) {
    SimCondition* condition = new SimCondition(sim, func, true);
    return *condition;
}


/*********************************************************/
/* -------------------- STATE CLASS -------------------- */
/*********************************************************/

StateRecord::StateRecord() {
    obj = nullptr; 
    state = "UND";
}

StateRecord::StateRecord(SimObject* _obj, ObjState _state)
:obj(_obj), state(_state) {}

SystemState::~SystemState() {
    delete_records(); 
}

void SystemState::delete_records() {
    records.clear();
}

void SystemState::add(const StateRecord &record) { 
    if (records.find(record.obj->descr) != records.end())
        cout << endl << "Already exists";
    else records.emplace(record.obj->descr, record);
}

void SystemState::update(const string &key, const StateRecord& record) {
    records.emplace(key, record);
}

void SystemState::add_more_info(const string& key, std::string value) { 
    records[key].more_info = value; 
}

bool SystemState::is_more_info(const string& key) {
    auto it = records.find(key);
    return((*it).second.more_info.length() > 0);
}

std::string SystemState::get_more_info(const string& key) const {
    auto it = records.find(key);
    return (*it).second.more_info;
}

StateRecord* SystemState::lookup_record(const string& name) { return &records[name]; }


void SystemState::log(ostream& os) {
    os << endl << "____________________________________________";
    os << endl << "System State @ t = " << time;
    os << endl << "--------------------------------------------";

    for (const auto & [key, record] : records) { // entry.first is a string
        os << "\n" << record.obj->descr << "::"<<record.state;
        if (record.more_info.length() > 0) os << "<" << record.more_info << ">";
    }
}

void SystemState::copy(SystemState& _parent) {  
    time = _parent.time;
    records.clear();
    
    // Deep copy from _parent
    for (const auto& [key, record] : _parent.records) {
        ObjState copy_state = record.state;
        StateRecord copy(record.obj, record.state);
        copy.more_info = record.more_info; 
        add(copy);
    }
}

/*********************************************************/
/* ---------------- STATE HISTORY CLASS ---------------- */
/*********************************************************/

SystemHistory::SystemHistory(System* _system):system(_system) {}

SystemHistory::~SystemHistory() { clear(); }

void SystemHistory::clear() {
    for (auto &state : states) delete state;
    states.clear();

    for (auto &action : actions) delete action;
    actions.clear();
}

void SystemHistory::log(ostream &out) { 
    for (SystemState* state : states) state->log(out); 
}

void SystemHistory::record_state(SystemState* _state) { states.push_back(_state); }

SystemState* SystemHistory::operator[](int index) { return states[index]; }

void SystemHistory::record_action(Action &action) { actions.push_back(&action); }

void SystemHistory::erase_states(SimTime from) {
    if (states.size() > 0) {
        while (states.back()->time > from) states.pop_back();
    }
}

// Extract recorded state or else interpolate
SystemState* SystemHistory::get_state_at_time(SimTime t) {
    SystemState* nearest = find_nearest_state(t);
    if (nearest != nullptr) {
        if (nearest->time == t) return nearest;
        else return system->interpolate_state(t, nearest);
    }
    return nearest;
}

SystemState* SystemHistory::find_nearest_state(SimTime t) {
    SystemState* nearest = nullptr;
    
    // Iterate in reverse: 
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        if ((*it)->time <= t) return (*it);
    }

    return nullptr; // Return last valid state or NULL
}

/*********************************************************/
/* ------------------- SYSTEM CLASS -------------------- */
/*********************************************************/

System::System(Sim& _sim) 
    :sim(_sim), history(this), state_zero(nullptr), current_state(nullptr) {
    sim.system = this;  // Backwards reference
}

System::~System() {
    if(current_state != nullptr) delete current_state;
    if(state_zero != nullptr) delete state_zero;
    cout << endl << "SYSTEM OBJECT DESTROYED";
}

void System::record_action(Action& _action) { history.record_action(_action); }

void System::simulate(bool log) { sim.run(); }

void System::simulate_from(SystemState& state, bool log) {
    restore_state(state); 
    simulate(log);
}

// Extract current states 
SystemState* System::extract_state(SimTime t) {
    SystemState* _state = new SystemState(t);
    for (SimObject* _obj : sim.obj) {
        StateRecord record(_obj, _obj->state);
        _state->add(record);
    }
    return _state;
}


/*********************************************************/
/* ------------------- ACTION CLASS -------------------- */
/*********************************************************/

Action::Action() : info(nullptr) {}
   
/*********************************************************/
/* ------------------- MEMORY USAGE -------------------- */
/*********************************************************/

size_t get_mem_used(const std::unordered_map<std::string, std::string>& info) {
    size_t total = sizeof(std::unordered_map<std::string, std::string>); // base container size
    for (const auto& [string_1, string_2] : info) {
        total += 2 * sizeof(std::string);
        total += string_1.capacity() * sizeof(char); // string contents (char array)
        total += string_2.capacity() * sizeof(char); // string contents (char array)
    }
    return total;
}

size_t get_mem_used(const std::unordered_map<std::string, StateRecord>& records) {
    size_t total = sizeof(System); // base container size
    for (const auto& [key, record] : records) {
        //cout << endl << sizeof(key) << " + " << key.capacity() * sizeof(char) << " + " << sizeof(std::pair<SimObject*, ObjState>);
        total += sizeof(key);    // string object overhead
        total += key.capacity() * sizeof(char); // string contents (char array)
        total += sizeof(std::pair<SimObject*, ObjState>);
    }
    return total;
}

size_t get_mem_used(const SystemState& state) {
    size_t total = sizeof(SystemState); // base container size
    total += get_mem_used(state.records); 
    return total; 
}

size_t get_mem_used(const SystemHistory& history) {
    size_t total = sizeof(SystemHistory); // base container size
    for (const auto& state : history.states) {
        total += sizeof(SystemState); 
        total += get_mem_used(*state); 
    }
    return total;
}

size_t get_mem_used(const System& system) {
    size_t total = sizeof(System); // base container size
    total += get_mem_used(system.history); 
    return total;
}

double to_gigabytes(size_t bytes) {
    size_t BYTES_PER_GB = 1073741824; // 1024^3
    double temp = static_cast<double>(bytes) / static_cast<double>(BYTES_PER_GB);
    return static_cast<double>(bytes) / static_cast<double>(BYTES_PER_GB);
}

double to_megabytes(size_t bytes) {
    size_t BYTES_PER_MB = 1048576; // 1024^2
    return static_cast<double>(bytes) / static_cast<double>(BYTES_PER_MB);
}