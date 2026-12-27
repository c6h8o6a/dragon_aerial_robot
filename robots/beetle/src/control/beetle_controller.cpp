#include <beetle/control/beetle_controller.h>
#include <beetle/control/thrust_calibration.h>
#include <XmlRpcValue.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

using namespace std;

namespace
{
  double numericMember(XmlRpc::XmlRpcValue& map, const std::string& key)
  {
    if (map.getType() != XmlRpc::XmlRpcValue::TypeStruct || !map.hasMember(key))
      throw std::runtime_error("missing motor calibration field: " + key);
    auto value = map[key];
    if (value.getType() == XmlRpc::XmlRpcValue::TypeInt)
      return static_cast<int>(value);
    if (value.getType() == XmlRpc::XmlRpcValue::TypeDouble)
      return static_cast<double>(value);
    throw std::runtime_error("non-numeric motor calibration field: " + key);
  }

  void configureThrustCalibration(const ros::NodeHandle& nh)
  {
    using namespace beetle_thrust_calibration;
    const std::string prefix = "controller/thrust_calibration/";
    bool enabled = false;
    if (nh.hasParam(prefix + "enabled") && !nh.getParam(prefix + "enabled", enabled))
      throw std::runtime_error("thrust_calibration/enabled must be boolean");

    // Always start from the immutable YAML nominal snapshot. Restarting the
    // controller or disabling calibration must never multiply an already
    // calibrated polynomial again.
    XmlRpc::XmlRpcValue nominal;
    const bool have_nominal = nh.getParam("motor_info_nominal", nominal);
    if (!have_nominal && enabled)
      throw std::runtime_error("thrust calibration requires motor_info_nominal in MotorInfo.yaml");
    if (have_nominal && nominal.getType() != XmlRpc::XmlRpcValue::TypeStruct)
      throw std::runtime_error("motor_info_nominal must be a dictionary");

    double k = 1.0;
    if (enabled) {
      int robot_id = 0;
      double k1 = 0.0, k3 = 0.0;
      if (!nh.getParam("robot_id", robot_id) || (robot_id != 1 && robot_id != 3) ||
          !nh.getParam(prefix + "beetle1", k1) || !nh.getParam(prefix + "beetle3", k3))
        throw std::runtime_error("thrust calibration requires robot_id 1 or 3 and both coefficients");
      // Validate both entries, even on the follower.
      scaleForce(1.0, k1);
      scaleForce(1.0, k3);
      k = robot_id == 1 ? k1 : k3;
    }

    if (have_nominal) {
      XmlRpc::XmlRpcValue effective = nominal;
      if (enabled) {
        if (numericMember(nominal, "pwm_conversion_mode") != 0)
          throw std::runtime_error("thrust calibration supports SQRT_MODE only");
        const double count = numericMember(nominal, "vel_ref_num");
        if (!std::isfinite(count) || count < 1 || count > 16 || std::floor(count) != count)
          throw std::runtime_error("invalid motor reference count");
        const double pmin = numericMember(nominal, "min_pwm");
        const double pmax = numericMember(nominal, "max_pwm");
        if (!(0 <= pmin && pmin < pmax && pmax <= 1))
          throw std::runtime_error("invalid PWM limits");
        // Keep the existing PWM at idle and force landing: these thresholds
        // are expressed in thrust units, not in PWM.
        for (const std::string key : {"min_thrust", "force_landing_thrust"}) {
          const double value = numericMember(nominal, key);
          if (value < 0) throw std::runtime_error("negative thrust threshold: " + key);
          effective[key] = scaleForce(value, k);
        }
        for (int i = 1; i <= static_cast<int>(count); ++i) {
          const std::string ref = "ref" + std::to_string(i);
          if (!nominal.hasMember(ref))
            throw std::runtime_error("missing motor reference: " + ref);
          auto& n = nominal[ref];
          SqrtReference curve{numericMember(n, "voltage"), numericMember(n, "max_thrust"),
                              {numericMember(n, "polynominal0"), numericMember(n, "polynominal1"),
                               numericMember(n, "polynominal2")}};
          const auto corrected = calibratedReference(curve, k);
          effective[ref]["max_thrust"] = corrected.max_thrust;
          for (int j = 0; j < 3; ++j)
            effective[ref]["polynominal" + std::to_string(j)] = corrected.coefficient[j];
        }
      }
      // Publish the complete validated map before any ControlBase or unified
      // controller reads it. No partial writes and no change during flight.
      nh.setParam("motor_info", effective);
    }
    nh.setParam(prefix + "applied_scale", k);
    if (enabled)
      ROS_WARN_STREAM("[ThrustCalibration] EXPERIMENTAL startup calibration, "
                      << nh.getNamespace() << ": k=" << k
                      << "; revalidate payload zero/bias and thrust margin");
    else
      ROS_INFO_STREAM("[ThrustCalibration] disabled for " << nh.getNamespace());
  }
}  // namespace

namespace aerial_robot_control
{
  BeetleController::BeetleController():
    GimbalrotorController(),
    pd_wrench_comp_mode_(false),
    pre_module_state_(SEPARATED),
    formation_desired_wrench_(Eigen::VectorXd::Zero(6)),
    formation_desired_wrench_weights_(Eigen::VectorXd::Zero(6)),
    formation_desired_wrench_timestamp_(-1.0),
    formation_desired_wrench_weights_timestamp_(-1.0),
    single_desired_wrench_(Eigen::VectorXd::Zero(6)),
    single_desired_wrench_timestamp_(-1.0),
    desired_wrench_timeout_(0.5),
    unified_control_mode_(false),
    prev_unified_control_mode_(false),
    module_observer_spatial_sum_timeout_(0.35),
    unified_external_wrench_feedback_(false),
    unified_external_wrench_feedback_gain_(0.3),
    unified_external_wrench_feedback_task_weight_(0.05),
    unified_external_wrench_feedback_settle_pos_(0.08),
    unified_external_wrench_feedback_settle_vel_(0.12),
    unified_external_wrench_feedback_bias_ready_(false),
    unified_external_wrench_feedback_bias_samples_(0),
    unified_external_wrench_feedback_bias_(Eigen::VectorXd::Zero(6)),
    unified_cmd_received_(false),
    unified_peer_stall_guard_(true),
    unified_peer_heartbeat_timeout_(0.8),
    prev_navi_state_for_diag_(-1),
    unified_reference_wrench_acc_(Eigen::VectorXd::Zero(6)),
    unified_reference_desired_wrench_(Eigen::VectorXd::Zero(6)),
    unified_reference_desired_wrench_weights_(Eigen::VectorXd::Zero(6)),
    unified_reference_observer_feedback_wrench_(Eigen::VectorXd::Zero(6)),
    unified_reference_observer_feedback_wrench_weights_(Eigen::VectorXd::Zero(6)),
    unified_reference_yaw_pid_raw_(0.0),
    unified_reference_leader_id_(-1),
    unified_reference_warmup_count_(0),
    unified_reference_warmup_frames_(20),
    unified_reference_timeout_(0.8),
    local_unified_cascade_setup_sent_(false),
    unified_torque_alloc_inv_pub_interval_(0.05),
    last_unified_torque_alloc_inv_pub_time_(-1.0),
    last_unified_command_pub_time_(-1.0),
    unified_towing_debug_log_(true),
    unified_towing_debug_log_period_(1.0),
    unified_command_stall_debug_(true),
    unified_command_stall_warn_gap_(0.30),
    unified_command_stall_trace_gap_(0.20),
    unified_command_stall_trace_duration_(0.25),
    unified_debug_stage_("init"),
    unified_debug_stage_time_(-1.0),
    unified_debug_cycle_start_time_(-1.0),
    unified_debug_trace_until_time_(-1.0),
    unified_heartbeat_pub_interval_(0.2),
    last_unified_heartbeat_pub_time_(-1.0),
    leader_target_pos_(0, 0, 0),
    leader_target_vel_(0, 0, 0),
    leader_target_acc_(0, 0, 0),
    leader_target_rpy_(0, 0, 0),
    leader_final_target_baselink_rpy_(0, 0, 0),
    leader_target_omega_(0, 0, 0),
    leader_target_ang_acc_(0, 0, 0),
    unified_transition_count_(-1),
    yaw_in_allocation_(false),
    gains_switched_(false)
  {
  }

  void BeetleController::initialize(ros::NodeHandle nh, ros::NodeHandle nhp,
                                    boost::shared_ptr<aerial_robot_model::RobotModel> robot_model,
                                    boost::shared_ptr<aerial_robot_estimation::StateEstimator> estimator,
                                    boost::shared_ptr<aerial_robot_navigation::BaseNavigator> navigator,
                                    double ctrl_loop_rate
                                    )
  {
    configureThrustCalibration(nh);
    GimbalrotorController::initialize(nh, nhp, robot_model, estimator, navigator, ctrl_loop_rate);
    wrench_pid_msg_.x.total.resize(1);
    wrench_pid_msg_.x.p_term.resize(1);
    wrench_pid_msg_.x.i_term.resize(1);
    wrench_pid_msg_.x.d_term.resize(1);
    wrench_pid_msg_.y.total.resize(1);
    wrench_pid_msg_.y.p_term.resize(1);
    wrench_pid_msg_.y.i_term.resize(1);
    wrench_pid_msg_.y.d_term.resize(1);
    wrench_pid_msg_.z.total.resize(1);
    wrench_pid_msg_.z.p_term.resize(1);
    wrench_pid_msg_.z.i_term.resize(1);
    wrench_pid_msg_.z.d_term.resize(1);
    wrench_pid_msg_.roll.total.resize(1);
    wrench_pid_msg_.roll.p_term.resize(1);
    wrench_pid_msg_.roll.i_term.resize(1);
    wrench_pid_msg_.roll.d_term.resize(1);
    wrench_pid_msg_.pitch.total.resize(1);
    wrench_pid_msg_.pitch.p_term.resize(1);
    wrench_pid_msg_.pitch.i_term.resize(1);
    wrench_pid_msg_.pitch.d_term.resize(1);
    wrench_pid_msg_.yaw.total.resize(1);
    wrench_pid_msg_.yaw.p_term.resize(1);
    wrench_pid_msg_.yaw.i_term.resize(1);
    wrench_pid_msg_.yaw.d_term.resize(1);

    beetle_robot_model_ = boost::dynamic_pointer_cast<BeetleRobotModel>(robot_model);
    beetle_navigator_ = boost::dynamic_pointer_cast<aerial_robot_navigation::BeetleNavigator>(navigator);
    external_wrench_lower_limit_ = Eigen::VectorXd::Zero(6);
    external_wrench_upper_limit_ = Eigen::VectorXd::Zero(6);
    rosParamInit();
    if(pd_wrench_comp_mode_) ROS_ERROR("PD & Wrench comp mode");
    external_wrench_compensation_pub_ = nh_.advertise<geometry_msgs::WrenchStamped>("external_wrench_compensation", 1);
    tagged_external_wrench_pub_ = nh_.advertise<beetle::TaggedWrench>("tagged_wrench", 1);
    whole_external_wrench_pub_ = nh_.advertise<geometry_msgs::WrenchStamped>("whole_wrench", 1);
    internal_wrench_pub_ = nh_.advertise<geometry_msgs::WrenchStamped>("internal_wrench", 1);
    wrench_comp_pid_pub_ = nh_.advertise<aerial_robot_msgs::PoseControlPid>("debug/wrench_comp/pid", 1);
    // [Step D'] Pairwise observer disagreement diagnostic (leader-only publish).
    inter_disagreement_pub_ = nh_.advertise<std_msgs::Float32MultiArray>("inter_disagreement", 1);
    model_error_estimate_pub_ = nh_.advertise<std_msgs::Float32MultiArray>("unified_control/model_error_estimate", 1);
    desired_ext_wrench_sub_ = nh_.subscribe("desired_external_wrench", 1, &BeetleController::desiredExternalWrenchCallback, this);
    desired_ext_wrench_weights_sub_ = nh_.subscribe("desired_external_wrench_weights", 1, &BeetleController::desiredExternalWrenchWeightsCallback, this);
    single_desired_wrench_sub_ = nh_.subscribe("single_desired_external_wrench", 1, &BeetleController::singleDesiredExternalWrenchCallback, this);
    formation_desired_wrench_sub_ = nh_.subscribe("formation_desired_wrench", 1, &BeetleController::formationDesiredWrenchCallback, this);
    formation_desired_wrench_weights_sub_ = nh_.subscribe("formation_desired_wrench_weights", 1, &BeetleController::formationDesiredWrenchWeightsCallback, this);
    int max_modules_num = beetle_navigator_->getMaxModuleNum();
    for(int i = 0; i < max_modules_num; i++){
      std::string module_name  = string("/") + beetle_navigator_->getMyName() + std::to_string(i+1);
      est_wrench_subs_.insert(make_pair(module_name, nh_.subscribe( module_name + string("/tagged_wrench"), 1, &BeetleController::estExternalWrenchCallback, this)));
      Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
      est_wrench_list_.insert(make_pair(i+1, wrench));
      est_wrench_receipt_stamps_[i+1] = -1.0;
      inter_wrench_list_.insert(make_pair(i+1, wrench));
      wrench_comp_list_.insert(make_pair(i+1, wrench));
      est_wrench_task_list_.insert(make_pair(i+1, wrench));
      est_residual_list_.insert(make_pair(i+1, wrench));
      est_wrench_task_subs_.insert(make_pair(module_name, nh_.subscribe( module_name + string("/est_wrench_task"), 1, &BeetleController::estWrenchTaskCallback, this)));
      est_wrench_task_pubs_[i+1] = nh_.advertise<beetle::TaggedWrench>(module_name + string("/est_wrench_task"), 1);
      desired_ext_wrench_pubs_[i+1] = nh_.advertise<geometry_msgs::WrenchStamped>(module_name + string("/desired_external_wrench"), 1);
      desired_ext_wrench_weights_pubs_[i+1] = nh_.advertise<std_msgs::Float32MultiArray>(module_name + string("/desired_external_wrench_weights"), 1);
      module_model_subs_.insert(make_pair(module_name, nh_.subscribe(module_name + string("/unified_control/module_model"), 1,
                                                                     &BeetleController::moduleModelCallback, this)));
      if (i + 1 != beetle_navigator_->getMyID()) {
        unified_peer_heartbeat_subs_[i+1] =
            nh_.subscribe<diagnostic_msgs::KeyValue>(
                module_name + string("/unified_control/heartbeat"), 1,
                boost::bind(&BeetleController::unifiedPeerHeartbeatCallback,
                            this, _1, i + 1));
      }
    }
    pid_controllers_.push_back(PID("f_x", wrench_comp_p_gain_, wrench_comp_i_gain_, wrench_comp_d_gain_));
    pid_controllers_.push_back(PID("f_y", wrench_comp_p_gain_, wrench_comp_i_gain_, wrench_comp_d_gain_));
    pid_controllers_.push_back(PID("f_z", wrench_comp_p_gain_, wrench_comp_i_gain_, wrench_comp_d_gain_));
    pid_controllers_.push_back(PID("t_x", wrench_comp_p_gain_, wrench_comp_i_gain_, wrench_comp_d_gain_));
    pid_controllers_.push_back(PID("t_y", wrench_comp_p_gain_, wrench_comp_i_gain_, wrench_comp_d_gain_));
    pid_controllers_.push_back(PID("t_z", wrench_comp_p_gain_, wrench_comp_i_gain_, wrench_comp_d_gain_));

    // Assemble debug publishers (global namespace)
    assemble_pid_pub_ = nh_.advertise<aerial_robot_msgs::PoseControlPid>("/assemble/debug/pose/pid", 10);
    assemble_vectoring_f_pub_ = nh_.advertise<std_msgs::Float32MultiArray>("/assemble/debug/vectoring_force", 1);
    assemble_formation_wrench_pub_ = nh_.advertise<geometry_msgs::WrenchStamped>("/assemble/debug/formation_wrench", 1);
    module_observer_spatial_sum_pub_ =
        nh_.advertise<geometry_msgs::WrenchStamped>(
            "/assemble/formation_observer/module_observer_spatial_sum", 1);
    module_observer_spatial_sum_status_pub_ =
        nh_.advertise<diagnostic_msgs::KeyValue>(
            "/assemble/formation_observer/module_observer_spatial_sum_status", 1, true);
    // Initialize assemble_pid_msg_ arrays
    auto initPidField = [](aerial_robot_msgs::Pid& f) {
      f.total.resize(1, 0); f.p_term.resize(1, 0); f.i_term.resize(1, 0); f.d_term.resize(1, 0);
    };
    initPidField(assemble_pid_msg_.x);
    initPidField(assemble_pid_msg_.y);
    initPidField(assemble_pid_msg_.z);
    initPidField(assemble_pid_msg_.roll);
    initPidField(assemble_pid_msg_.pitch);
    initPidField(assemble_pid_msg_.yaw);

    ros::NodeHandle control_nh(nh_, "controller");
    ros::NodeHandle wrench_nh(control_nh, "wrench_comp");
    std::vector<int> indices = {FX, FY, FZ, TX, TY, TZ};
    pid_reconf_servers_.push_back(boost::make_shared<PidControlDynamicConfig>(wrench_nh));
    pid_reconf_servers_.back()->setCallback(boost::bind(&BeetleController::cfgPidCallback, this, _1, _2, indices));

    // Unified-mode XY/Z dynamic reconfigure servers
    ros::NodeHandle unified_xy_nh(control_nh, "unified_xy");
    unified_xy_reconf_server_ = boost::make_shared<PidControlDynamicConfig>(unified_xy_nh);
    unified_xy_reconf_server_->setCallback(boost::bind(&BeetleController::cfgUnifiedPidCallback, this, _1, _2, std::vector<int>{X, Y}, boost::ref(unified_xy_gains_)));

    ros::NodeHandle unified_z_nh(control_nh, "unified_z");
    unified_z_reconf_server_ = boost::make_shared<PidControlDynamicConfig>(unified_z_nh);
    unified_z_reconf_server_->setCallback(boost::bind(&BeetleController::cfgUnifiedPidCallback, this, _1, _2, std::vector<int>{Z}, boost::ref(unified_z_gains_)));

    ros::NodeHandle unified_yaw_nh(control_nh, "unified_yaw");
    unified_yaw_reconf_server_ = boost::make_shared<PidControlDynamicConfig>(unified_yaw_nh);
    unified_yaw_reconf_server_->setCallback(boost::bind(&BeetleController::cfgUnifiedPidCallback, this, _1, _2, std::vector<int>{YAW}, boost::ref(unified_yaw_gains_)));

    prev_comp_update_time_ = -1;

    // Initialize unified controller (unified_control_mode_ is read by rosParamInit)
    unified_controller_ = std::make_shared<BeetleUnifiedController>();
    unified_controller_->initialize(nh_, beetle_robot_model_, beetle_navigator_, estimator_);
    // Initialize formation-level momentum observer (Phase U2)
    formation_observer_ = std::make_shared<FormationMomentumObserver>();
    formation_observer_->initialize(nh_);
    unified_reference_pub_ = nh_.advertise<beetle::UnifiedControlReference>("unified_control/reference", 1);
    module_model_pub_ = nh_.advertise<beetle::ModuleModel>("unified_control/module_model", 1, true);
    // Publishers to this module's own spinal (same topic names as GimbalrotorController)
    follower_thrust_pub_ = nh_.advertise<spinal::FourAxisCommand>("four_axes/command", 1);
    follower_gimbal_pub_ = nh_.advertise<sensor_msgs::JointState>("gimbals_ctrl", 1);
    unified_heartbeat_pub_ = nh_.advertise<diagnostic_msgs::KeyValue>("unified_control/heartbeat", 1);

    // Service for toggling unified control mode
    ros::NodeHandle srv_nh(nh_, "controller");
    set_unified_mode_srv_ = srv_nh.advertiseService("set_unified_mode",
                                                     &BeetleController::setUnifiedModeCb, this);
  }

  void BeetleController::markUnifiedDebugStage(const char* stage)
  {
    const double now = ros::Time::now().toSec();
    const char* prev_stage = unified_debug_stage_ ? unified_debug_stage_ : "unset";
    const double prev_stage_age =
        (unified_debug_stage_time_ >= 0.0) ? now - unified_debug_stage_time_ : -1.0;

    unified_debug_stage_ = stage;
    unified_debug_stage_time_ = now;
    publishUnifiedHeartbeat("stage", now);

    if (!unified_command_stall_debug_ || !unified_control_mode_) return;

    const double since_pub =
        (last_unified_command_pub_time_ >= 0.0)
            ? now - last_unified_command_pub_time_ : -1.0;
    if (since_pub >= unified_command_stall_trace_gap_) {
      const double trace_until = now + unified_command_stall_trace_duration_;
      if (trace_until > unified_debug_trace_until_time_) {
        unified_debug_trace_until_time_ = trace_until;
      }
    }
    if (unified_debug_trace_until_time_ < now) return;

    const double cycle_age =
        (unified_debug_cycle_start_time_ >= 0.0)
            ? now - unified_debug_cycle_start_time_ : -1.0;
    const int module_state = beetle_navigator_ ? beetle_navigator_->getModuleState() : -1;
    const int my_id = beetle_navigator_ ? beetle_navigator_->getMyID() : -1;
    const int nav_state = navigator_ ? navigator_->getNaviState() : -1;
    ROS_DEBUG(
        "[UnifiedStallTrace] id=%d stage=%s prev=%s prev_age=%.4f "
        "nav=%d module_state=%d since_pub=%.4f cycle_age=%.4f control_ts=%.4f",
        my_id, stage, prev_stage, prev_stage_age, nav_state, module_state,
        since_pub, cycle_age, control_timestamp_);
  }

  void BeetleController::reportUnifiedCommandGap(const char* event, double gap, double now)
  {
    if (!unified_command_stall_debug_ || gap < unified_command_stall_warn_gap_) return;
    publishUnifiedHeartbeat(event, now, true);

    const double trace_until = now + unified_command_stall_trace_duration_;
    if (trace_until > unified_debug_trace_until_time_) {
      unified_debug_trace_until_time_ = trace_until;
    }

    const double stage_age =
        (unified_debug_stage_time_ >= 0.0) ? now - unified_debug_stage_time_ : -1.0;
    const double cycle_age =
        (unified_debug_cycle_start_time_ >= 0.0)
            ? now - unified_debug_cycle_start_time_ : -1.0;
    const int module_state = beetle_navigator_ ? beetle_navigator_->getModuleState() : -1;
    const int my_id = beetle_navigator_ ? beetle_navigator_->getMyID() : -1;
    const int nav_state = navigator_ ? navigator_->getNaviState() : -1;
    ROS_WARN(
        "[UnifiedStall] id=%d event=%s gap=%.4f last_stage=%s stage_age=%.4f "
        "nav=%d module_state=%d cycle_age=%.4f last_pub=%.4f control_ts=%.4f",
        my_id, event, gap, unified_debug_stage_ ? unified_debug_stage_ : "unset",
        stage_age, nav_state, module_state, cycle_age,
        last_unified_command_pub_time_, control_timestamp_);
  }

  void BeetleController::publishUnifiedHeartbeat(const char* event, double now, bool force)
  {
    if (!unified_control_mode_ || unified_heartbeat_pub_interval_ <= 0.0) return;
    if (!force && last_unified_heartbeat_pub_time_ >= 0.0 &&
        now - last_unified_heartbeat_pub_time_ < unified_heartbeat_pub_interval_) {
      return;
    }
    last_unified_heartbeat_pub_time_ = now;

    const int my_id = beetle_navigator_ ? beetle_navigator_->getMyID() : -1;
    const int module_state = beetle_navigator_ ? beetle_navigator_->getModuleState() : -1;
    const int nav_state = navigator_ ? navigator_->getNaviState() : -1;
    const bool force_landing = navigator_ ? navigator_->getForceLandingFlag() : false;
    const double since_pub =
        (last_unified_command_pub_time_ >= 0.0)
            ? now - last_unified_command_pub_time_ : -1.0;
    const double stage_age =
        (unified_debug_stage_time_ >= 0.0) ? now - unified_debug_stage_time_ : -1.0;
    const double cycle_age =
        (unified_debug_cycle_start_time_ >= 0.0)
            ? now - unified_debug_cycle_start_time_ : -1.0;
    bool unified_cmd_received_snapshot = false;
    ros::Time unified_cmd_stamp_snapshot;
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_cmd_received_snapshot = unified_cmd_received_;
      unified_cmd_stamp_snapshot = unified_cmd_stamp_;
    }
    const double reference_age =
        (unified_cmd_received_snapshot && !unified_cmd_stamp_snapshot.isZero())
            ? now - unified_cmd_stamp_snapshot.toSec() : -1.0;

    diagnostic_msgs::KeyValue msg;
    msg.key = unified_debug_stage_ ? unified_debug_stage_ : "unset";

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(4)
       << "event=" << (event ? event : "periodic")
       << " id=" << my_id
       << " nav=" << nav_state
       << " module_state=" << module_state
       << " force_landing=" << (force_landing ? 1 : 0)
       << " since_pub=" << since_pub
       << " stage_age=" << stage_age
       << " cycle_age=" << cycle_age
       << " ref_age=" << reference_age
       << " last_pub=" << last_unified_command_pub_time_
       << " control_ts=" << control_timestamp_;
    msg.value = ss.str();
    unified_heartbeat_pub_.publish(msg);
  }

  void BeetleController::unifiedPeerHeartbeatCallback(
      const diagnostic_msgs::KeyValue::ConstPtr& msg,
      int module_id)
  {
    (void)msg;
    std::lock_guard<std::mutex> lock(unified_peer_heartbeat_mutex_);
    unified_peer_heartbeat_stamp_[module_id] = ros::Time::now().toSec();
  }

  void BeetleController::resetToIndependentHover()
  {
    // Restore PID gains to pid_controllers_ (local state only, not yet sent)
    restoreIndependentGains();

    // ORDER MATTERS: send matrix FIRST, then gains.
    // spinal's rpyGainCallback() calls thrustGainMapping() which uses the
    // current torque_allocation_matrix_inv. If we send gains before the matrix,
    // thrustGainMapping() computes per-motor gains using the stale formation-level
    // matrix × independent-mode torque gains → wrong values for up to one frame.
    // By sending the matrix first, torqueAllocationMatrixInvCallback() stores it
    // AND calls thrustGainMapping() with the old torque_p/d_gain (cascade values).
    // Then rpyGainCallback() overwrites torque_p/d_gain and calls thrustGainMapping()
    // again with the now-correct matrix → correct per-motor gains immediately.
    sendTorqueAllocationMatrixInv();  // single-module alloc matrix (from GimbalrotorController)
    setAttitudeGains();               // independent-mode P/I/D gains

    // Reset target to current state (zero initial error)
    tf::Vector3 cur_pos = estimator_->getPos(Frame::COG, estimate_mode_);
    navigator_->setXyControlMode(aerial_robot_navigation::POS_CONTROL_MODE);
    navigator_->setTargetPosX(cur_pos.x());
    navigator_->setTargetPosY(cur_pos.y());
    navigator_->setTargetPosZ(cur_pos.z());
    navigator_->setTargetVelX(0);
    navigator_->setTargetVelY(0);

    double cur_yaw = estimator_->getEuler(Frame::COG, estimate_mode_).z();
    navigator_->setTargetYaw(cur_yaw);
    navigator_->setTargetOmegaZ(0);

    // Sync target_pos_candidate_ (CoM frame) = cur_pos(CoG) + com_conversion
    // to ensure convertTargetPosFromCoG2CoM() recovers the correct CoG target.
    tf::Transform cog2com_tf;
    tf::transformKDLToTF(beetle_navigator_->getCog2CoM<KDL::Frame>(), cog2com_tf);
    tf::Matrix3x3 cog_orient;
    tf::matrixEigenToTF(beetle_robot_model_->getCogDesireOrientation<Eigen::Matrix3d>(), cog_orient);
    tf::Vector3 com_conv = cog_orient * tf::Matrix3x3(tf::createQuaternionFromYaw(cur_yaw)) * cog2com_tf.getOrigin();
    beetle_navigator_->setTargetPosCandX(cur_pos.x() + com_conv.x());
    beetle_navigator_->setTargetPosCandY(cur_pos.y() + com_conv.y());
    beetle_navigator_->setTargetPosCandZ(cur_pos.z() + com_conv.z());
    beetle_navigator_->syncPreTargetPos();

    // Seed Z I-term with gravity compensation.
    // Skip if force landing / halt — robot is on ground.
    if (navigator_->getForceLandingFlag() ||
        navigator_->getNaviState() == aerial_robot_navigation::STOP_STATE) {
      pid_controllers_.at(Z).setErrI(0);
    } else {
      double gravity_acc = aerial_robot_estimation::G;
      double Ki_z = std::max(pid_controllers_.at(Z).getIGain(), 1e-6);
      double z_i_limit = pid_controllers_.at(Z).getLimitI() / Ki_z;
      double seeded_z_i = boost::algorithm::clamp(gravity_acc / Ki_z, -z_i_limit, z_i_limit);
      pid_controllers_.at(Z).setErrI(seeded_z_i);
    }

    // Clear RP/XY I-terms
    pid_controllers_.at(ROLL).setErrI(0);
    pid_controllers_.at(PITCH).setErrI(0);
    pid_controllers_.at(X).setErrI(0);
    pid_controllers_.at(Y).setErrI(0);

    // Reset wrench comp timer to avoid abnormal du on first post-exit frame
    prev_comp_update_time_ = -1;

    pwm_observer_paused_ = false;
    // Phase U2: deactivate formation observer on exiting unified mode
    if (formation_observer_) {
      formation_observer_->setActive(false);
      formation_observer_->reset();
      ROS_INFO("[UnifiedCtrl] Formation observer deactivated (reset + inactive)");
    }

    // Re-init single-module momentum observer on unified exit. The observer is
    // also used for short-term unified residual diagnostics, so do not carry
    // momentum/integral state across controller modes.
    prev_est_wrench_timestamp_ = 0;
    integrate_term_ = Eigen::VectorXd::Zero(6);
    est_external_wrench_ = Eigen::VectorXd::Zero(6);
    init_sum_momentum_ = Eigen::VectorXd::Zero(6);
    ROS_INFO("[UnifiedCtrl] Single-module observer re-initialized (timestamp/integrate/est zeroed)");

    // Clear formation-observer FF on mode exit to avoid stale values
    pid_controllers_.at(X).setPersistentFF(0.0);
    pid_controllers_.at(Y).setPersistentFF(0.0);
    pid_controllers_.at(Z).setPersistentFF(0.0);
    pid_controllers_.at(ROLL).setPersistentFF(0.0);
    pid_controllers_.at(PITCH).setPersistentFF(0.0);
    pid_controllers_.at(YAW).setPersistentFF(0.0);
    clearInternalWrenchState();
  }

  void BeetleController::clearInternalWrenchState()
  {
    {
      std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
      for (auto& kv : est_wrench_list_) kv.second = Eigen::VectorXd::Zero(6);
      for (auto& kv : est_residual_list_) kv.second = Eigen::VectorXd::Zero(6);
      for (auto& kv : inter_wrench_list_) kv.second = Eigen::VectorXd::Zero(6);
      for (auto& kv : wrench_comp_list_) kv.second = Eigen::VectorXd::Zero(6);
      formation_desired_wrench_.setZero();
      formation_desired_wrench_weights_.setZero();
      formation_desired_wrench_timestamp_ = -1.0;
      formation_desired_wrench_weights_timestamp_ = -1.0;
      single_desired_wrench_.setZero();
      single_desired_wrench_timestamp_ = -1.0;
      unified_external_wrench_feedback_bias_ready_ = false;
      unified_external_wrench_feedback_bias_samples_ = 0;
      unified_external_wrench_feedback_bias_ = Eigen::VectorXd::Zero(6);
    }
  }

  void BeetleController::initUnifiedMode(bool is_leader)
  {
    tf::Vector3 cur_pos = estimator_->getPos(Frame::COG, estimate_mode_);
    unified_controller_->resetFormationGeometry();
    if (!unified_controller_->updateFormationGeometry()) {
    ROS_ERROR(
        "[UnifiedCtrl] Initial formation geometry update failed");
    }

    // Determine whether we are switching from stable hover (I-terms accumulated)
    // or starting from the ground (I-terms ≈ 0, no migration needed).
    bool from_hover = (navigator_->getNaviState() == aerial_robot_navigation::HOVER_STATE);

    navigator_->setXyControlMode(aerial_robot_navigation::POS_CONTROL_MODE);
    navigator_->setTargetVelX(0);
    navigator_->setTargetVelY(0);
    navigator_->setTargetAccX(0);
    navigator_->setTargetAccY(0);

    if (from_hover) {
      // Hover → Unified: reset target position to current state so PID starts with zero error.
      navigator_->setTargetPosX(cur_pos.x());
      navigator_->setTargetPosY(cur_pos.y());
      navigator_->setTargetPosZ(cur_pos.z());
    } else {
      // Ground start: preserve the navigator's existing target_pos_z (set by motorArming
      // to takeoff_height_). Only reset XY to current position. The takeoff ramp
      // in BaseNavigator needs target_z = takeoff_height to know where to climb to.
      navigator_->setTargetPosX(cur_pos.x());
      navigator_->setTargetPosY(cur_pos.y());
      // Do NOT override target_pos_z — keep the takeoff_height set by motorArming().
      ROS_INFO("[UnifiedCtrl] Ground start: preserving target_z=%.3f (takeoff_height), cur_z=%.3f",
               navigator_->getTargetPos().z(), cur_pos.z());
    }

    double cur_yaw = estimator_->getEuler(Frame::COG, estimate_mode_).z();
    navigator_->setTargetYaw(cur_yaw);
    navigator_->setTargetOmegaZ(0);
    beetle_navigator_->setUnifiedControlMode(true);

    // Unified roll/pitch uses local PC-side slow I in target_wrench_acc(3,4)
    // while spinal owns the high-bandwidth P+D inner loop. Reset RP/XY I on
    // entry so each module starts from its own measured hover state.
    pid_controllers_.at(ROLL).setErrI(0);
    pid_controllers_.at(PITCH).setErrI(0);
    pid_controllers_.at(X).setErrI(0);
    pid_controllers_.at(Y).setErrI(0);

    if (from_hover) {
      // ===== Hover → Unified: Z I-term bumpless transfer (de-gravity) =====
      // Independent mode I-term implicitly carries gravity (≈ G). Unified mode has
      // explicit gravity FF in target_wrench_acc(2), so subtract gravity from the
      // I-term to keep the total Z command continuous across the switch.
      // This is the entire LF↔unified bumpless-transfer mechanism — no seed
      // bucket, no integral freeze, no Ki boost.
      double i_output_old = pid_controllers_.at(Z).getITerm();
      tf::Matrix3x3 uav_rot_mig = estimator_->getOrientation(Frame::COG, estimate_mode_);
      tf::Vector3 gravity_w_mig(0, 0, aerial_robot_estimation::G);
      tf::Vector3 gravity_cog_mig = uav_rot_mig.inverse() * gravity_w_mig;
      double gravity_ff_z = gravity_cog_mig.z();
      double i_output_degrav = i_output_old - gravity_ff_z;

      double Ki = std::max(pid_controllers_.at(Z).getIGain(), 1e-6);
      double iz_new = i_output_degrav / Ki;
      double iz_limit = pid_controllers_.at(Z).getLimitI() / Ki;
      if (!std::isfinite(iz_new)) iz_new = 0.0;
      iz_new = boost::algorithm::clamp(iz_new, -iz_limit, iz_limit);
      pid_controllers_.at(Z).setErrI(iz_new);

      ROS_INFO("[UnifiedCtrl] Z bumpless transfer (hover→unified): "
               "i_old=%.4f, gravity_ff=%.4f, i_degrav=%.4f, err_i=%.4f (limit=±%.1f)",
               i_output_old, gravity_ff_z, i_output_degrav, iz_new, iz_limit);
    } else {
      pid_controllers_.at(Z).setErrI(0);
      ROS_INFO("[UnifiedCtrl] Ground start: Z/RP/XY I-terms zeroed (naviState=%d)",
               navigator_->getNaviState());
    }

    if (is_leader) {
      sendCascadeSetup();     // reads from unified_*_gains_ directly, order-independent
      local_unified_cascade_setup_sent_ = true;  // leader one-shot is owned by BeetleUnifiedController
    } else {
      local_unified_cascade_setup_sent_ = false;
      // follower: gimbal_dof + alloc_inv + gains are sent together by the
      // local one-shot after the first successful allocation.
      ensureUnifiedReferenceSubscription();
    }
    applyUnifiedGains();      // set unified PID gains into pid_controllers_ for PC loop
    unified_transition_count_ = 0;
    unified_reference_warmup_count_ = 0;
    last_unified_torque_alloc_inv_pub_time_ = ros::Time::now().toSec();
    last_unified_command_pub_time_ = -1.0;
    last_unified_heartbeat_pub_time_ = -1.0;
    if (is_leader) {
      std::lock_guard<std::mutex> lock(unified_peer_heartbeat_mutex_);
      unified_peer_heartbeat_stamp_.clear();
    }

    // Activate formation observer on entering unified LEADER mode.
    // Follower does NOT run observer (leader is the observation point).
    if (is_leader && formation_observer_) {
      formation_observer_->reset();
      formation_observer_->setActive(true);
      ROS_INFO("[UnifiedCtrl] Formation observer activated (reset + active)");
    }

    // Start the per-module momentum observer from the unified-mode state.
    // Its output feeds only the LF-style residual diagnostic by default; the
    // secondary allocation path remains disabled unless the gain is set > 0.
    prev_est_wrench_timestamp_ = 0;
    integrate_term_ = Eigen::VectorXd::Zero(6);
    est_external_wrench_ = Eigen::VectorXd::Zero(6);
    init_sum_momentum_ = Eigen::VectorXd::Zero(6);
    ROS_INFO("[UnifiedCtrl] Single-module observer reset for unified residual diagnostics");

    ROS_INFO("[UnifiedCtrl] %s id=%d mode switch: reset targets, %s, "
             "applied unified PID gains, starting local warmup window (%d frames), t=%.4f",
             is_leader ? "LEADER" : "FOLLOWER",
             beetle_navigator_->getMyID(),
             is_leader ? "sent/deferred cascade setup to own spinal"
                       : "deferred local gimbal_dof/alloc_inv/gains until matrix ready",
             unified_reference_warmup_frames_, ros::Time::now().toSec());
    clearInternalWrenchState();
  }

  void BeetleController::controlCore()
  {
    std::map<int, bool> assembly_flag = beetle_navigator_->getAssemblyFlags();
    int max_modules_num = beetle_navigator_->getMaxModuleNum();
    int module_state = beetle_navigator_-> getModuleState();
    bool comp_update_flag = false;
    double comp_update_interval = 1  / comp_term_update_freq_;
    
    // Note: unified_control_mode_ is now read in update() before routing,
    // so controlCore() always sees the up-to-date value.

    // ======== Unified Control Mode (symmetric local control) ========
    // Both LEADER and FOLLOWER run the full 6-DOF outer PID + formation allocation
    // locally using their own estimator data. This eliminates the network/CPU delay
    // from leader→follower reference propagation and allows each module to react
    // to its own state (IMU/odom) without contamination by a stale peer reference.
    // LEADER additionally broadcasts a debug reference (for monitoring) and runs
    // the formation-level momentum observer.
    if (unified_control_mode_ &&
        (module_state == LEADER || module_state == FOLLOWER) &&
        module_state != SEPARATED) {
      markUnifiedDebugStage("control_core_unified_branch");
      bool is_leader = (module_state == LEADER);
      // Two independent edges trigger (re)initialization:
      //   - role_changed: module just became LEADER/FOLLOWER (assembly/reconfig)
      //   - mode_just_entered: unified mode just turned on this cycle
      bool role_changed = (pre_module_state_ != module_state);
      bool mode_just_entered = !prev_unified_control_mode_;
      if (role_changed || mode_just_entered) {
        markUnifiedDebugStage("init_unified_enter");
        initUnifiedMode(is_leader);
        markUnifiedDebugStage("init_unified_exit");
      }
      prev_unified_control_mode_ = true;
      markUnifiedDebugStage("run_common_enter");
      runUnifiedControlCommon(is_leader);
      markUnifiedDebugStage("run_common_exit");
      pre_module_state_ = module_state;
      return;
    }

    // (Legacy per-branch bodies removed — both leader and follower now share runUnifiedControlCommon.)

    // ======== Unified → Leader-Follower Transition (T4.4) ========
    // Runs ONLY when we were previously in unified mode and now exited.
    // If we never entered unified (prev_unified_control_mode_ == false), there
    // is nothing to restore — and crucially, we must NOT touch the rosparam,
    // otherwise a freshly-set service request can be silently overwritten.
    //
    // Restored items:
    //   1. spinal attitude PID gains (via restoreIndependentGains in resetToIndependentHover)
    //   2. target position → current position (avoid P-term spike)
    //   3. Z I-term seeded with gravity (avoid altitude drop)
    //   4. RP/XY I-terms cleared (unified I-term values meaningless for independent mode)
    //   5. target_pos_candidate_ synced (used by CoG→CoM conversion)
    if (prev_unified_control_mode_) {
      ROS_WARN("[UnifiedCtrl] id=%d exiting unified mode → restoring independent hover state",
               beetle_navigator_->getMyID());
      resetToIndependentHover();  // calls restoreIndependentGains() → clears gains_switched_

      prev_unified_control_mode_ = false;
      unified_controller_->resetCascadeAllocSent();
      unified_controller_->resetQPState();
      unified_controller_->resetFormationGeometry();
      unified_reference_warmup_count_ = 0;
      local_unified_cascade_setup_sent_ = false;
      last_unified_torque_alloc_inv_pub_time_ = -1.0;
      last_unified_command_pub_time_ = -1.0;
      last_unified_heartbeat_pub_time_ = -1.0;
      beetle_navigator_->setUnifiedControlMode(false);

      ros::NodeHandle control_nh(nh_, "controller");
      control_nh.setParam("unified_control_mode", false);
    }
    
    if(beetle_navigator_->getControlFlag() &&
       module_state != SEPARATED){
      calcInteractionWrench();
      comp_update_flag = true;
    }else{
      {
        std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
        for(int i = 0; i < max_modules_num; i++){
          est_wrench_list_[i+1] = Eigen::VectorXd::Zero(6);
          inter_wrench_list_[i+1] = Eigen::VectorXd::Zero(6);
          wrench_comp_list_[i+1] = Eigen::VectorXd::Zero(6);
        }
      }
    }

    double mass_inv = 1 / beetle_robot_model_->getMass();
    Eigen::Matrix3d inertia_inv = (beetle_robot_model_->getInertia<Eigen::Matrix3d>()).inverse();
    int my_id = beetle_navigator_->getMyID();
    Eigen::VectorXd lf_task_ff_acc = Eigen::VectorXd::Zero(6);
    bool lf_task_ff_active = false;
    if(beetle_navigator_->getControlFlag() &&
       !unified_control_mode_){
      Eigen::VectorXd task_wrench_cog = Eigen::VectorXd::Zero(6);
      {
        std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
        const double now = ros::Time::now().toSec();
        const double desired_wrench_age =
            now - formation_desired_wrench_timestamp_;
        const bool desired_wrench_fresh =
            formation_desired_wrench_timestamp_ > 0.0 &&
            desired_wrench_age >= 0.0 &&
            (desired_wrench_timeout_ <= 0.0 ||
             desired_wrench_age <= desired_wrench_timeout_);

        if(module_state == SEPARATED){
          const double single_wrench_age =
              now - single_desired_wrench_timestamp_;
          const bool single_wrench_fresh =
              single_desired_wrench_timestamp_ > 0.0 &&
              single_wrench_age >= 0.0 &&
              (desired_wrench_timeout_ <= 0.0 ||
               single_wrench_age <= desired_wrench_timeout_);
          // A single Beetle has no formation decomposition. Consume only the
          // dedicated body-frame command at its own CoG.
          // Limit this direct path to independent hover so a stale demo cannot
          // inject feedforward during takeoff, landing, or force landing.
          const bool independent_hover =
              navigator_->getNaviState() == aerial_robot_navigation::HOVER_STATE &&
              !navigator_->getForceLandingFlag();
          lf_task_ff_active = single_wrench_fresh && independent_hover;
          if(lf_task_ff_active) task_wrench_cog = single_desired_wrench_;
        }else{
          // An assembled module receives its spatially decomposed share from
          // est_wrench_task_list_, preserving the existing LF semantics.
          lf_task_ff_active =
              desired_wrench_fresh && est_wrench_task_list_.count(my_id) > 0;
          if(lf_task_ff_active) task_wrench_cog = est_wrench_task_list_[my_id];
        }
      }
      if(lf_task_ff_active && task_wrench_cog.size() == 6 &&
         task_wrench_cog.allFinite() && task_wrench_cog.norm() > 1e-6){
        Eigen::Matrix3d yaw_rot;
        double cur_yaw = estimator_->getEuler(Frame::COG, estimate_mode_).z();
        tf::matrixTFToEigen(tf::Matrix3x3(tf::createQuaternionFromYaw(cur_yaw)), yaw_rot);
        Eigen::VectorXd task_wrench_world = task_wrench_cog;
        task_wrench_world.head(3) = yaw_rot * task_wrench_cog.head(3);
        lf_task_ff_acc.head(3) = mass_inv * task_wrench_world.head(3);
        lf_task_ff_acc.tail(3) = inertia_inv * task_wrench_world.tail(3);
      }else{
        lf_task_ff_active = false;
      }
    }

    // Direct single-UAV task wrench uses reversible persistent feedforward on
    // all six axes. Clear every slot immediately on assembly so a role
    // transition cannot carry even one cycle of a single-module command into
    // LF control (whose first compensation update may return early).
    if(module_state != SEPARATED){
      pid_controllers_.at(X).setPersistentFF(0.0);
      pid_controllers_.at(Y).setPersistentFF(0.0);
      pid_controllers_.at(Z).setPersistentFF(0.0);
      pid_controllers_.at(ROLL).setPersistentFF(0.0);
      pid_controllers_.at(PITCH).setPersistentFF(0.0);
      pid_controllers_.at(YAW).setPersistentFF(0.0);
    }

    if(module_state == FOLLOWER &&
       pd_wrench_comp_mode_ &&
       beetle_navigator_->getControlFlag()&&
       !beetle_navigator_->pseudo_assembly_mode_){

      /* set proper gains for wrench comp */
      int module_num = 0;
      Eigen::VectorXd wrench_comp_term_cog = Eigen::VectorXd::Zero(6);
      {
        std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
        for(const auto & item : est_wrench_list_){
          if(assembly_flag[item.first]){
            module_num ++;
          }
        }
        wrench_comp_term_cog = wrench_comp_list_[my_id]; // regarding cog
      }
      std::vector<int> wrench_indices = {FX, FY, FZ, TX, TY, TZ};
      for(const auto& index: wrench_indices)
        {
          pid_controllers_.at(index).setPGain(wrench_comp_p_gain_ / std::pow(2, module_num -2) );
          pid_controllers_.at(index).setDGain(wrench_comp_d_gain_ / std::pow(2, module_num -2) );
          pid_controllers_.at(index).setIGain(wrench_comp_i_gain_ / std::pow(2, module_num -2) );
        }
      Eigen::Matrix3d cog_rot;
      tf::matrixTFToEigen(estimator_->getOrientation(Frame::COG, estimate_mode_), cog_rot);
      Eigen::VectorXd wrench_comp_term = wrench_comp_term_cog; 
      wrench_comp_term.head(3) = cog_rot * wrench_comp_term.head(3); // regarding world

      /* current version: I term reconfig method */
      /* The legacy LF wrench_comp path subtracts the command-side task share
         upstream. The same task share is injected separately here as LF task
         feedforward; unified mode uses neither path. */
      Eigen::VectorXd I_reconfig_acc_cog_term = Eigen::VectorXd::Zero(6);
      I_reconfig_acc_cog_term.head(3) = mass_inv * wrench_comp_term.head(3);
      I_reconfig_acc_cog_term.tail(3) = inertia_inv * wrench_comp_term.tail(3); //inavailable
      Eigen::VectorXd lf_total_acc_term = I_reconfig_acc_cog_term + lf_task_ff_acc;

      double IGain_Fx = pid_controllers_.at(X).getIGain();
      double IGain_Fy = pid_controllers_.at(Y).getIGain();
      double IGain_Fz = pid_controllers_.at(Z).getIGain();
      double IGain_Tx = pid_controllers_.at(ROLL).getIGain();
      double IGain_Ty = pid_controllers_.at(PITCH).getIGain();
      double IGain_Tz = pid_controllers_.at(YAW).getIGain();

      double du;
      if(prev_comp_update_time_ < 0){
        prev_comp_update_time_ = ros::Time::now().toSec();
        return;
      }else{
        du = ros::Time::now().toSec() - prev_comp_update_time_;
        prev_comp_update_time_ = ros::Time::now().toSec();
        if (du < 0.0) du = 0.0;
        if (du > 0.1) du = 0.1;  // clamp callback-stall gaps
      }

      pid_controllers_.at(FX).updateWoVel(I_reconfig_acc_cog_term(0) / IGain_Fx, du);
      pid_controllers_.at(FY).updateWoVel(I_reconfig_acc_cog_term(1) / IGain_Fy, du);
      pid_controllers_.at(FZ).updateWoVel(I_reconfig_acc_cog_term(2) / IGain_Fz, du);
      pid_controllers_.at(TX).updateWoVel(I_reconfig_acc_cog_term(3) / IGain_Tx, du);
      pid_controllers_.at(TY).updateWoVel(I_reconfig_acc_cog_term(4) / IGain_Ty, du);
      pid_controllers_.at(TZ).updateWoVel(I_reconfig_acc_cog_term(5) / IGain_Tz, du);

      I_comp_Fx_ = pid_controllers_.at(FX).result();
      I_comp_Fy_ = pid_controllers_.at(FY).result();
      I_comp_Fz_ = pid_controllers_.at(FZ).result();
      I_comp_Tx_ = pid_controllers_.at(TX).result();
      I_comp_Ty_ = pid_controllers_.at(TY).result();
      I_comp_Tz_ = pid_controllers_.at(TZ).result();

      // Task acceleration is withdrawable feedforward and must never enter
      // ICompTerm, which accumulates into the pose PID integral every cycle.
      // Keep the legacy residual-compensation semantics separate below.
      pid_controllers_.at(X).setPersistentFF(lf_total_acc_term(0));
      pid_controllers_.at(Y).setPersistentFF(lf_total_acc_term(1));
      pid_controllers_.at(Z).setPersistentFF(lf_task_ff_acc(2));
      pid_controllers_.at(ROLL).setPersistentFF(lf_task_ff_acc(3));
      pid_controllers_.at(PITCH).setPersistentFF(lf_task_ff_acc(4));
      pid_controllers_.at(YAW).setPersistentFF(lf_task_ff_acc(5));
      pid_controllers_.at(X).setICompTerm(0.0);
      pid_controllers_.at(Y).setICompTerm(0.0);
      pid_controllers_.at(Z).setICompTerm(I_comp_Fz_);
      pid_controllers_.at(ROLL).setICompTerm(I_comp_Tx_);
      pid_controllers_.at(PITCH).setICompTerm(I_comp_Ty_);
      pid_controllers_.at(YAW).setICompTerm(I_comp_Tz_);

      geometry_msgs::WrenchStamped wrench_msg;
      wrench_msg.header.stamp.fromSec(estimator_->getImuLatestTimeStamp());
      wrench_msg.wrench.force.x = lf_total_acc_term(0);
      wrench_msg.wrench.force.y = lf_total_acc_term(1);
      wrench_msg.wrench.force.z = lf_total_acc_term(2);
      wrench_msg.wrench.torque.x = lf_total_acc_term(3);
      wrench_msg.wrench.torque.y = lf_total_acc_term(4);
      wrench_msg.wrench.torque.z = lf_total_acc_term(5);
      external_wrench_compensation_pub_.publish(wrench_msg);

      /* publish wrench comp pid value*/
      wrench_pid_msg_.header.stamp.fromSec(estimator_->getImuLatestTimeStamp());
      wrench_pid_msg_.x.total.at(0) = pid_controllers_.at(FX).result();
      wrench_pid_msg_.x.p_term.at(0) = pid_controllers_.at(FX).getPTerm();
      wrench_pid_msg_.x.i_term.at(0) = pid_controllers_.at(FX).getITerm();
      wrench_pid_msg_.x.d_term.at(0) = pid_controllers_.at(FX).getDTerm();

      wrench_pid_msg_.y.total.at(0) = pid_controllers_.at(FY).result();
      wrench_pid_msg_.y.p_term.at(0) = pid_controllers_.at(FY).getPTerm();
      wrench_pid_msg_.y.i_term.at(0) = pid_controllers_.at(FY).getITerm();
      wrench_pid_msg_.y.d_term.at(0) = pid_controllers_.at(FY).getDTerm();

      wrench_pid_msg_.z.total.at(0) = pid_controllers_.at(FZ).result();
      wrench_pid_msg_.z.p_term.at(0) = pid_controllers_.at(FZ).getPTerm();
      wrench_pid_msg_.z.i_term.at(0) = pid_controllers_.at(FZ).getITerm();
      wrench_pid_msg_.z.d_term.at(0) = pid_controllers_.at(FZ).getDTerm();
      
      wrench_pid_msg_.roll.total.at(0) = pid_controllers_.at(TX).result();
      wrench_pid_msg_.roll.p_term.at(0) = pid_controllers_.at(TX).getPTerm();
      wrench_pid_msg_.roll.i_term.at(0) = pid_controllers_.at(TX).getITerm();
      wrench_pid_msg_.roll.d_term.at(0) = pid_controllers_.at(TX).getDTerm();

      wrench_pid_msg_.pitch.total.at(0) = pid_controllers_.at(TY).result();
      wrench_pid_msg_.pitch.p_term.at(0) = pid_controllers_.at(TY).getPTerm();
      wrench_pid_msg_.pitch.i_term.at(0) = pid_controllers_.at(TY).getITerm();
      wrench_pid_msg_.pitch.d_term.at(0) = pid_controllers_.at(TY).getDTerm();

      wrench_pid_msg_.yaw.total.at(0) = pid_controllers_.at(TZ).result();
      wrench_pid_msg_.yaw.p_term.at(0) = pid_controllers_.at(TZ).getPTerm();
      wrench_pid_msg_.yaw.i_term.at(0) = pid_controllers_.at(TZ).getITerm();
      wrench_pid_msg_.yaw.d_term.at(0) = pid_controllers_.at(TZ).getDTerm();

      wrench_comp_pid_pub_.publish(wrench_pid_msg_);
    }else{
      pid_controllers_.at(FX).reset();
      pid_controllers_.at(FY).reset();
      pid_controllers_.at(FZ).reset();
      pid_controllers_.at(TX).reset();
      pid_controllers_.at(TY).reset();
      pid_controllers_.at(TZ).reset();

      if(module_state == SEPARATED){
        // Independent task commands are direct, withdrawable feedforward.
        // Do not use ICompTerm here: that API accumulates into PID err_i and
        // would leave a residual after the command watchdog expires.
        pid_controllers_.at(X).setPersistentFF(lf_task_ff_acc(0));
        pid_controllers_.at(Y).setPersistentFF(lf_task_ff_acc(1));
        pid_controllers_.at(Z).setPersistentFF(lf_task_ff_acc(2));
        pid_controllers_.at(ROLL).setPersistentFF(lf_task_ff_acc(3));
        pid_controllers_.at(PITCH).setPersistentFF(lf_task_ff_acc(4));
        pid_controllers_.at(YAW).setPersistentFF(lf_task_ff_acc(5));
        pid_controllers_.at(X).setICompTerm(0.0);
        pid_controllers_.at(Y).setICompTerm(0.0);
        pid_controllers_.at(Z).setICompTerm(0.0);
        pid_controllers_.at(ROLL).setICompTerm(0.0);
        pid_controllers_.at(PITCH).setICompTerm(0.0);
        pid_controllers_.at(YAW).setICompTerm(0.0);
      }else{
        // Leader / non-wrench-comp formation modules still receive their
        // decomposed task share; residual compensation is follower-only.
        pid_controllers_.at(X).setPersistentFF(lf_task_ff_acc(0));
        pid_controllers_.at(Y).setPersistentFF(lf_task_ff_acc(1));
        pid_controllers_.at(Z).setPersistentFF(lf_task_ff_acc(2));
        pid_controllers_.at(ROLL).setPersistentFF(lf_task_ff_acc(3));
        pid_controllers_.at(PITCH).setPersistentFF(lf_task_ff_acc(4));
        pid_controllers_.at(YAW).setPersistentFF(lf_task_ff_acc(5));
        pid_controllers_.at(X).setICompTerm(0.0);
        pid_controllers_.at(Y).setICompTerm(0.0);
        pid_controllers_.at(Z).setICompTerm(0.0);
        pid_controllers_.at(ROLL).setICompTerm(0.0);
        pid_controllers_.at(PITCH).setICompTerm(0.0);
        pid_controllers_.at(YAW).setICompTerm(0.0);
      }
    }
      
    GimbalrotorController::controlCore();

    pre_module_state_ = module_state;
    
  }

  bool BeetleController::update()
  {
    // unified_control_mode_ is the single source of truth. It is mutated only by:
    //   1. setUnifiedModeCb (explicit user/script intent)
    //   2. T4.3 below (force_landing/halt auto-exit)
    //   3. FOLLOWER auto-latch (callback + safety net below)
    // We deliberately do NOT re-read it from rosparam each cycle — doing so
    // would let any external setParam (config reload / other tools / our own
    // T4.4 cleanup writing back) silently flip the controller mode mid-flight.
    // The setParam writes elsewhere are now broadcast-only (for rqt/Python).
    bool unified_cmd_received_snapshot = false;
    ros::Time unified_cmd_stamp_snapshot;
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_cmd_received_snapshot = unified_cmd_received_;
      unified_cmd_stamp_snapshot = unified_cmd_stamp_;
    }

    // ======== One-shot takeoff diagnostic ========
    // On the rising edge into TAKEOFF_STATE, snapshot the unified-mode wiring
    // so silent mode mismatches (e.g. leader still in legacy while follower in
    // unified) are immediately visible in the log.
    {
      int navi_state = navigator_->getNaviState();
      if (navi_state == aerial_robot_navigation::TAKEOFF_STATE &&
          prev_navi_state_for_diag_ != aerial_robot_navigation::TAKEOFF_STATE) {
        ROS_INFO("[UnifiedCtrl] takeoff snapshot: id=%d module_state=%d unified_mode=%s prev_unified=%s",
                 beetle_navigator_->getMyID(),
                 beetle_navigator_->getModuleState(),
                 unified_control_mode_ ? "ON" : "OFF",
                 prev_unified_control_mode_ ? "ON" : "OFF");
      }
      prev_navi_state_for_diag_ = navi_state;
    }

    // ======== Auto-latch: FOLLOWER safety net ========
    // If this module is a FOLLOWER and has recently received unified references
    // from the LEADER, but unified_control_mode_ is false (e.g. rosparam was
    // overwritten by config reload, node restart, or race condition), force it on.
    // This is a secondary check complementing the callback-level auto-latch.
    if (!unified_control_mode_ && unified_cmd_received_snapshot &&
        beetle_navigator_->getModuleState() == FOLLOWER)
    {
      double age = (ros::Time::now() - unified_cmd_stamp_snapshot).toSec();
      const int latch_navi_state = navigator_->getNaviState();
      const bool latch_allowed =
          !navigator_->getForceLandingFlag() &&
          (latch_navi_state == aerial_robot_navigation::HOVER_STATE ||
           latch_navi_state == aerial_robot_navigation::TAKEOFF_STATE);
      if (age < 0.5) {
        if (latch_allowed) {
          ROS_WARN_THROTTLE(1.0, "[UnifiedCtrl] FOLLOWER id=%d auto-latch in update(): "
                   "unified reference fresh (age=%.3fs) but mode is off — forcing ON",
                   beetle_navigator_->getMyID(), age);
          unified_control_mode_ = true;
          ros::NodeHandle ctrl_nh(nh_, "controller");
          ctrl_nh.setParam("unified_control_mode", true);
        } else {
          ROS_WARN_THROTTLE(1.0, "[UnifiedCtrl] FOLLOWER id=%d suppress auto-latch: "
                            "nav=%d force_landing=%d age=%.3fs",
                            beetle_navigator_->getMyID(), latch_navi_state,
                            navigator_->getForceLandingFlag(), age);
        }
      }
    }

    // ======== FOLLOWER leader-reference stale guard ========
    // FOLLOWER still computes allocation locally, but its formation target comes
    // from the LEADER reference. If that heartbeat disappears in flight, reuse
    // the existing force-landing path instead of continuing with a stale target.
    if (unified_control_mode_ &&
        beetle_navigator_->getModuleState() == FOLLOWER &&
        unified_cmd_received_snapshot &&
        unified_reference_timeout_ > 0.0 &&
        !navigator_->getForceLandingFlag()) {
      const double age = (ros::Time::now() - unified_cmd_stamp_snapshot).toSec();
      const int navi_state = navigator_->getNaviState();
      const bool in_flight =
          (navi_state == aerial_robot_navigation::TAKEOFF_STATE ||
           navi_state == aerial_robot_navigation::HOVER_STATE ||
           navi_state == aerial_robot_navigation::LAND_STATE);
      if (in_flight && age > unified_reference_timeout_) {
        ROS_ERROR_THROTTLE(
            0.5,
            "[UnifiedCtrl] FOLLOWER id=%d leader reference stale: age=%.3fs "
            "> timeout=%.3fs, requesting force landing",
            beetle_navigator_->getMyID(), age, unified_reference_timeout_);
        navigator_->requestForceLanding();
      }
    }

    // ======== LEADER peer-heartbeat stale guard ========
    // FOLLOWERs already force-land when the leader reference disappears. The
    // symmetric guard on the LEADER catches a crashed/stalled FOLLOWER so the
    // formation does not keep solving unified allocation with a missing peer.
    if (unified_control_mode_ &&
        unified_peer_stall_guard_ &&
        beetle_navigator_->getModuleState() == LEADER &&
        unified_peer_heartbeat_timeout_ > 0.0 &&
        unified_transition_count_ > unified_reference_warmup_frames_ &&
        !navigator_->getForceLandingFlag()) {
      const int navi_state = navigator_->getNaviState();
      const bool in_flight =
          (navi_state == aerial_robot_navigation::TAKEOFF_STATE ||
           navi_state == aerial_robot_navigation::HOVER_STATE ||
           navi_state == aerial_robot_navigation::LAND_STATE);
      if (in_flight) {
        const double now = ros::Time::now().toSec();
        const std::vector<int> assembled_ids = beetle_navigator_->getAssemblyIds();
        std::map<int, double> peer_stamp_snapshot;
        {
          std::lock_guard<std::mutex> lock(unified_peer_heartbeat_mutex_);
          peer_stamp_snapshot = unified_peer_heartbeat_stamp_;
        }
        for (const int peer_id : assembled_ids) {
          if (peer_id == beetle_navigator_->getMyID()) continue;

	  BeetleUnifiedController::ModuleModelDescriptor model;
	  if (!unified_controller_->getModuleModelDescriptor(peer_id, model)) {
	    ROS_ERROR_THROTTLE(1.0,
			       "Missing ModuleModel id=%d", peer_id);
	    navigator_->requestForceLanding();
	    break;
	  }
	  if (model.is_passive) continue;
 
          const auto it = peer_stamp_snapshot.find(peer_id);
          const double age = (it == peer_stamp_snapshot.end()) ? -1.0 : now - it->second;
          if (it == peer_stamp_snapshot.end() ||
              age > unified_peer_heartbeat_timeout_) {
            ROS_ERROR_THROTTLE(
                0.5,
                "[UnifiedCtrl] LEADER id=%d peer heartbeat stale: peer=%d age=%.3fs "
                "timeout=%.3fs, requesting force landing",
                beetle_navigator_->getMyID(), peer_id, age,
                unified_peer_heartbeat_timeout_);
            navigator_->requestForceLanding();
            break;
          }
        }
      }
    }

    // ======== T4.3: Auto-exit unified mode on force landing / halt ========
    // When LEADER detects force_landing or halt (STOP_STATE) while in unified mode,
    // immediately clear unified_control_mode_ so BOTH LEADER and all FOLLOWERs
    // fall through to the T4.4 exit path in controlCore(). This prevents the
    // dangerous scenario where LEADER stops publishing commands while FOLLOWERs
    // are still in hold-last phase with non-zero thrust on the ground.
    if (unified_control_mode_ && prev_unified_control_mode_) {
      int navi_state = navigator_->getNaviState();
      bool force_landing = navigator_->getForceLandingFlag();
      bool halt_state = (navi_state == aerial_robot_navigation::STOP_STATE);

      if (force_landing || halt_state) {
        ROS_ERROR("[T4.3] Auto-exit unified mode: %s detected — clearing unified_control_mode for all modules",
                  force_landing ? "FORCE_LANDING" : "HALT");
        unified_control_mode_ = false;
        {
          std::lock_guard<std::mutex> lock(unified_reference_mutex_);
          unified_cmd_received_ = false;
          unified_cmd_stamp_ = ros::Time(0);
        }
        // Write to rosparam so FOLLOWERs also pick up the change on next cycle
        ros::NodeHandle control_nh(nh_, "controller");
        control_nh.setParam("unified_control_mode", false);
      }
    }

    if (unified_control_mode_) {
      unified_debug_cycle_start_time_ = ros::Time::now().toSec();
      markUnifiedDebugStage("update_enter");
      if (last_unified_command_pub_time_ >= 0.0) {
        reportUnifiedCommandGap("update_entry_gap",
                                unified_debug_cycle_start_time_ - last_unified_command_pub_time_,
                                unified_debug_cycle_start_time_);
      }
      int module_state = beetle_navigator_->getModuleState();

      /* In unified control mode, every assembled module (LEADER and FOLLOWER)
         now runs the full controller locally in controlCore(). There is no
         wait-for-reference freeze anymore — each module produces its own
         thrust/gimbal commands from its own state.

         We still need:
           1. ControlBase::update() for activation/timing checks
           2. controlCore() for the local PID + unified allocation + pickup
           3. PoseLinearController::sendCmd() for PID debug publishing

         Bypass GimbalrotorController::update() which would publish competing
         four_axes/command from the single-module control path. */
      markUnifiedDebugStage("base_update_enter");
      bool base_ok = ControlBase::update();
      markUnifiedDebugStage(base_ok ? "base_update_ok" : "base_update_gated");
      if (!base_ok) {
        const double now = ros::Time::now().toSec();
        const double since_pub =
            (last_unified_command_pub_time_ >= 0.0)
                ? now - last_unified_command_pub_time_ : -1.0;
        publishUnifiedHeartbeat("base_gated", now, true);
        ROS_DEBUG_THROTTLE(
            0.5,
            "[UnifiedCtrl Cmd] id=%d role=%s stage=base_gated nav=%d "
            "module_state=%d since_pub=%.3f control_timestamp=%.4f unified=%s",
            beetle_navigator_->getMyID(),
            module_state == LEADER ? "LEADER" :
                (module_state == FOLLOWER ? "FOLLOWER" : "OTHER"),
            navigator_->getNaviState(), module_state, since_pub,
            control_timestamp_, unified_control_mode_ ? "ON" : "OFF");
        return false;
      }

      if (module_state != LEADER && module_state != FOLLOWER) {
        markUnifiedDebugStage("role_gated");
        publishUnifiedHeartbeat("role_gated", ros::Time::now().toSec(), true);
        ROS_DEBUG_THROTTLE(
            0.5,
            "[UnifiedCtrl Cmd] id=%d role=OTHER stage=role_gated nav=%d "
            "module_state=%d unified=ON suppressing_LF_command=1",
            beetle_navigator_->getMyID(), navigator_->getNaviState(),
            module_state);
        return false;
      }

      markUnifiedDebugStage("control_core_enter");
      controlCore();
      markUnifiedDebugStage("control_core_exit");
      markUnifiedDebugStage("pose_sendcmd_enter");
      PoseLinearController::sendCmd();
      markUnifiedDebugStage("pose_sendcmd_exit");
      return true;
    }

    /* Non-unified mode: use the full GimbalrotorController update chain
       (sendGimbalCommand + PoseLinearController::update -> controlCore + sendCmd) */
    return GimbalrotorController::update();
  }

  void BeetleController::reset()
  {
    GimbalrotorController::reset();
    pid_controllers_.at(FX).reset();
    pid_controllers_.at(FY).reset();
    pid_controllers_.at(FZ).reset();
    pid_controllers_.at(TX).reset();
    pid_controllers_.at(TY).reset();
    pid_controllers_.at(TZ).reset();
    pid_controllers_.at(X).setICompTerm(0.0);
    pid_controllers_.at(Y).setICompTerm(0.0);
    pid_controllers_.at(Z).setICompTerm(0.0);
    pid_controllers_.at(ROLL).setICompTerm(0.0);
    pid_controllers_.at(PITCH).setICompTerm(0.0);
    pid_controllers_.at(YAW).setICompTerm(0.0);
    pid_controllers_.at(X).setPersistentFF(0.0);
    pid_controllers_.at(Y).setPersistentFF(0.0);
    pid_controllers_.at(Z).setPersistentFF(0.0);
    pid_controllers_.at(ROLL).setPersistentFF(0.0);
    pid_controllers_.at(PITCH).setPersistentFF(0.0);
    pid_controllers_.at(YAW).setPersistentFF(0.0);

    // Clear unified mode FOLLOWER state so that stale commands are not
    // forwarded when switching back to unified mode.
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_cmd_received_ = false;
      unified_cmd_stamp_ = ros::Time(0);
    }
    unified_reference_sub_.shutdown();
    unified_reference_leader_id_ = -1;
    unified_reference_warmup_count_ = 0;
    unified_controller_->clearFormationModelOverride();
  }

  void BeetleController::ensureUnifiedReferenceSubscription()
  {
    if (beetle_navigator_->getModuleState() != FOLLOWER) return;

    int leader_id = beetle_navigator_->getLeaderID();
    if (leader_id <= 0 || leader_id == beetle_navigator_->getMyID()) return;
    if (leader_id == unified_reference_leader_id_) return;

    std::string leader_ns = std::string("/") + beetle_navigator_->getMyName()
                            + std::to_string(leader_id);
    unified_reference_sub_.shutdown();
    unified_reference_sub_ = nh_.subscribe(leader_ns + "/unified_control/reference", 1,
                                           &BeetleController::unifiedReferenceCallback, this);
    unified_reference_leader_id_ = leader_id;
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_cmd_received_ = false;
      unified_cmd_stamp_ = ros::Time(0);
    }

    ROS_INFO("[UnifiedCtrl] FOLLOWER id=%d subscribed to unified reference: %s",
             beetle_navigator_->getMyID(),
             (leader_ns + "/unified_control/reference").c_str());
  }

  bool BeetleController::publishLocalUnifiedCommand()
  {
    markUnifiedDebugStage("publish_command_enter");
    spinal::FourAxisCommand local_cmd;
    if (!unified_controller_->buildModuleThrustCommand(beetle_navigator_->getMyID(), local_cmd)) {
      markUnifiedDebugStage("publish_command_build_failed");
      ROS_WARN_THROTTLE(0.5, "[UnifiedCtrl] id=%d failed to pick local module block from unified allocation",
                        beetle_navigator_->getMyID());
      return false;
    }
    markUnifiedDebugStage("publish_command_built");

    unified_thrust_cmd_ = local_cmd;
    markUnifiedDebugStage("publish_command_ros_publish_enter");
    follower_thrust_pub_.publish(unified_thrust_cmd_);
    markUnifiedDebugStage("publish_command_ros_publish_exit");
    const double now = ros::Time::now().toSec();
    const double dt_prev =
        (last_unified_command_pub_time_ >= 0.0)
            ? now - last_unified_command_pub_time_ : -1.0;
    if (dt_prev >= 0.0) {
      reportUnifiedCommandGap("publish_gap_recovered", dt_prev, now);
    }
    last_unified_command_pub_time_ = now;

    double max_abs_component = 0.0;
    double max_pair_norm = 0.0;
    for (size_t i = 0; i < unified_thrust_cmd_.base_thrust.size(); i++) {
      max_abs_component =
          std::max(max_abs_component,
                   static_cast<double>(std::abs(unified_thrust_cmd_.base_thrust[i])));
    }
    for (size_t i = 0; i + 1 < unified_thrust_cmd_.base_thrust.size(); i += 2) {
      const double fx = unified_thrust_cmd_.base_thrust[i];
      const double fz = unified_thrust_cmd_.base_thrust[i + 1];
      max_pair_norm = std::max(max_pair_norm, std::sqrt(fx * fx + fz * fz));
    }
    ROS_DEBUG_THROTTLE(
        5.0,
        "[UnifiedCtrl Cmd] id=%d stage=publish nav=%d module_state=%d "
        "dt_prev=%.3f elems=%zu max_pair=%.2f max_abs_comp=%.2f "
        "angles=(%.3f,%.3f,%.3f)",
        beetle_navigator_->getMyID(), navigator_->getNaviState(),
        beetle_navigator_->getModuleState(), dt_prev,
        unified_thrust_cmd_.base_thrust.size(), max_pair_norm,
        max_abs_component,
        unified_thrust_cmd_.angles[0], unified_thrust_cmd_.angles[1],
        unified_thrust_cmd_.angles[2]);
    markUnifiedDebugStage("publish_command_exit");
    return true;
  }

  bool BeetleController::publishLocalUnifiedTorqueAllocationMatrixInv()
  {
    spinal::TorqueAllocationMatrixInv msg;
    if (!unified_controller_->buildModuleTorqueAllocationMatrixInv(beetle_navigator_->getMyID(), msg)) {
      ROS_WARN_THROTTLE(0.5, "[UnifiedCtrl] id=%d failed to build local torque_allocation_matrix_inv",
                        beetle_navigator_->getMyID());
      return false;
    }

    torque_allocation_matrix_inv_pub_.publish(msg);
    return true;
  }

  bool BeetleController::sendLocalUnifiedCascadeSetupOnce()
  {
    if (local_unified_cascade_setup_sent_) return true;

    sendFollowerCascadeSetup();

    if (!publishLocalUnifiedTorqueAllocationMatrixInv()) {
      return false;
    }

    sendFollowerCascadeGains();
    local_unified_cascade_setup_sent_ = true;
    ROS_INFO("[UnifiedCtrl] FOLLOWER id=%d one-shot local cascade setup: "
             "gimbal_dof + alloc_inv + gains sent to own spinal",
             beetle_navigator_->getMyID());
    return true;
  }

  void BeetleController::publishUnifiedReference(const Eigen::VectorXd& target_wrench_acc,
                                                 const Eigen::VectorXd& desired_wrench,
                                                 const Eigen::VectorXd& desired_wrench_weights,
                                                 const Eigen::VectorXd& observer_feedback_wrench,
                                                 const Eigen::VectorXd& observer_feedback_wrench_weights,
                                                 double yaw_pid_raw)
  {
    beetle::UnifiedControlReference msg;
    msg.header.stamp = ros::Time::now();
    msg.wrench_acc.force.x = target_wrench_acc(0);
    msg.wrench_acc.force.y = target_wrench_acc(1);
    msg.wrench_acc.force.z = target_wrench_acc(2);
    msg.wrench_acc.torque.x = target_wrench_acc(3);
    msg.wrench_acc.torque.y = target_wrench_acc(4);
    msg.wrench_acc.torque.z = target_wrench_acc(5);
    msg.desired_wrench.force.x = desired_wrench(0);
    msg.desired_wrench.force.y = desired_wrench(1);
    msg.desired_wrench.force.z = desired_wrench(2);
    msg.desired_wrench.torque.x = desired_wrench(3);
    msg.desired_wrench.torque.y = desired_wrench(4);
    msg.desired_wrench.torque.z = desired_wrench(5);
    for (int i = 0; i < 6; ++i) {
      msg.desired_wrench_weights[i] =
          desired_wrench_weights.size() == 6 ? desired_wrench_weights(i) : 0.0;
    }
    msg.observer_feedback_wrench.force.x =
        observer_feedback_wrench.size() == 6 ? observer_feedback_wrench(0) : 0.0;
    msg.observer_feedback_wrench.force.y =
        observer_feedback_wrench.size() == 6 ? observer_feedback_wrench(1) : 0.0;
    msg.observer_feedback_wrench.force.z =
        observer_feedback_wrench.size() == 6 ? observer_feedback_wrench(2) : 0.0;
    msg.observer_feedback_wrench.torque.x =
        observer_feedback_wrench.size() == 6 ? observer_feedback_wrench(3) : 0.0;
    msg.observer_feedback_wrench.torque.y =
        observer_feedback_wrench.size() == 6 ? observer_feedback_wrench(4) : 0.0;
    msg.observer_feedback_wrench.torque.z =
        observer_feedback_wrench.size() == 6 ? observer_feedback_wrench(5) : 0.0;
    for (int i = 0; i < 6; ++i) {
      msg.observer_feedback_wrench_weights[i] =
          observer_feedback_wrench_weights.size() == 6
              ? observer_feedback_wrench_weights(i) : 0.0;
    }
    msg.formation_mass = unified_controller_->getFormationMass();
    const Eigen::Vector3d& formation_cog_offset = unified_controller_->getFormationCogOffset();
    msg.formation_cog_offset.x = formation_cog_offset.x();
    msg.formation_cog_offset.y = formation_cog_offset.y();
    msg.formation_cog_offset.z = formation_cog_offset.z();
    const Eigen::Matrix3d& formation_inertia = unified_controller_->getFormationInertia();
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        msg.formation_inertia[r * 3 + c] = formation_inertia(r, c);
      }
    }
    msg.yaw_pid_raw = yaw_pid_raw;

    // Phase B: broadcast leader's navigator setpoints. Followers reconstruct
    // their per-module reference from these via rigid-formation kinematics.
    // Keep PID target attitude and physical baselink attitude separate: unified
    // roll/pitch tilt lives in final_target_baselink_rpy, not target_rpy_.
    {
      tf::Vector3 lt_pos     = navigator_->getTargetPos();
      tf::Vector3 lt_vel     = navigator_->getTargetVel();
      tf::Vector3 lt_acc     = navigator_->getTargetAcc();
      tf::Vector3 lt_rpy     = navigator_->getTargetRPY();
      tf::Vector3 lt_final_baselink_rpy = beetle_navigator_->getFinalTargetBaselinkRPY();
      tf::Vector3 lt_omega   = navigator_->getTargetOmega();
      tf::Vector3 lt_ang_acc = navigator_->getTargetAngAcc();
      lt_final_baselink_rpy.setZ(lt_rpy.z());
      msg.leader_target_pos.x     = lt_pos.x();     msg.leader_target_pos.y     = lt_pos.y();     msg.leader_target_pos.z     = lt_pos.z();
      msg.leader_target_vel.x     = lt_vel.x();     msg.leader_target_vel.y     = lt_vel.y();     msg.leader_target_vel.z     = lt_vel.z();
      msg.leader_target_acc.x     = lt_acc.x();     msg.leader_target_acc.y     = lt_acc.y();     msg.leader_target_acc.z     = lt_acc.z();
      msg.leader_target_rpy.x     = lt_rpy.x();     msg.leader_target_rpy.y     = lt_rpy.y();     msg.leader_target_rpy.z     = lt_rpy.z();
      msg.leader_final_target_baselink_rpy.x = lt_final_baselink_rpy.x();
      msg.leader_final_target_baselink_rpy.y = lt_final_baselink_rpy.y();
      msg.leader_final_target_baselink_rpy.z = lt_final_baselink_rpy.z();
      msg.leader_target_omega.x   = lt_omega.x();   msg.leader_target_omega.y   = lt_omega.y();   msg.leader_target_omega.z   = lt_omega.z();
      msg.leader_target_ang_acc.x = lt_ang_acc.x(); msg.leader_target_ang_acc.y = lt_ang_acc.y(); msg.leader_target_ang_acc.z = lt_ang_acc.z();
    }

    unified_reference_pub_.publish(msg);

    ROS_DEBUG_THROTTLE(
        5.0,
        "[UnifiedCtrl Cmd] id=%d stage=ref_pub stamp=%.4f mass=%.3f "
        "wrench_z=%.3f pitch_alloc=%.3f yaw_raw=%.3f",
        beetle_navigator_->getMyID(),
        msg.header.stamp.toSec(),
        msg.formation_mass,
        target_wrench_acc(2),
        target_wrench_acc(4),
        yaw_pid_raw);
  }

  void BeetleController::publishModuleModel()
  {
    if (!beetle_robot_model_ || !unified_controller_) return;

    BeetleUnifiedController::ModuleModelDescriptor model;
    model.mass = beetle_robot_model_->getMass();
    // RobotModel exposes inertia/origins in its attitude-dependent virtual CoG
    // axes. ModuleModel is a latched rigid-body description, so normalize the
    // snapshot back to physical baselink axes before caching/broadcasting it.
    const Eigen::Matrix3d cog_from_body =
        beetle_robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();
    const Eigen::Matrix3d inertia_cog =
        beetle_robot_model_->getInertia<Eigen::Matrix3d>();
    model.inertia =
        cog_from_body.transpose() * inertia_cog * cog_from_body;
    model.rotor_origins_from_cog =
        beetle_robot_model_->getRotorsOriginFromCog<Eigen::Vector3d>();
    for (auto& origin : model.rotor_origins_from_cog) {
      origin = cog_from_body.transpose() * origin;
    }
    model.rotor_direction = beetle_robot_model_->getRotorDirection();
    model.mf_rate = beetle_robot_model_->getMFRate();

    const int my_id = beetle_navigator_->getMyID();
    const int rotor_num = beetle_robot_model_->getRotorNum();
    if (!model.valid(rotor_num)) {
      ROS_WARN_THROTTLE(1.0,
                        "[UnifiedCtrl] ModuleModel publish blocked id=%d mass=%.6f inertia_finite=%d rotor_origins=%zu rotor_dirs=%zu rotor_num=%d mf_rate=%.6f",
                        my_id, model.mass, model.inertia.allFinite(),
                        model.rotor_origins_from_cog.size(), model.rotor_direction.size(),
                        rotor_num, model.mf_rate);
      return;
    }

    unified_controller_->setModuleModelDescriptor(my_id, model);

    beetle::ModuleModel msg;
    msg.header.stamp = ros::Time::now();
    msg.id = my_id;
    msg.is_passive = false;
    msg.mass = model.mass;
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        msg.inertia[r * 3 + c] = model.inertia(r, c);
      }
    }
    msg.rotor_origin_from_cog.resize(model.rotor_origins_from_cog.size());
    for (size_t i = 0; i < model.rotor_origins_from_cog.size(); i++) {
      msg.rotor_origin_from_cog[i].x = model.rotor_origins_from_cog[i].x();
      msg.rotor_origin_from_cog[i].y = model.rotor_origins_from_cog[i].y();
      msg.rotor_origin_from_cog[i].z = model.rotor_origins_from_cog[i].z();
    }
    msg.rotor_direction.resize(rotor_num);
    for (int r = 0; r < rotor_num; r++) {
      msg.rotor_direction[r] = static_cast<int8_t>(model.rotor_direction.at(r + 1));
    }
    msg.mf_rate = model.mf_rate;
    module_model_pub_.publish(msg);
    ROS_INFO_THROTTLE(5.0,
                      "[UnifiedCtrl] Published body-fixed ModuleModel snapshot id=%d mass=%.3f rotors=%zu dirs=%zu mf_rate=%.6f",
                      my_id, msg.mass, msg.rotor_origin_from_cog.size(),
                      msg.rotor_direction.size(), msg.mf_rate);
  }

  void BeetleController::moduleModelCallback(const beetle::ModuleModel& msg)
  {
    if (!unified_controller_ || msg.id == 0) {
      ROS_WARN_THROTTLE(1.0,
                        "[UnifiedCtrl] Reject ModuleModel msg: controller_ready=%d id=%d mass=%.6f",
                        static_cast<int>(static_cast<bool>(unified_controller_)),
                        msg.id, msg.mass);
      return;
    }

    BeetleUnifiedController::ModuleModelDescriptor model;
    model.is_passive = msg.is_passive;
    model.mass = msg.mass;
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        model.inertia(r, c) = msg.inertia[r * 3 + c];
      }
    }
    model.rotor_origins_from_cog.resize(msg.rotor_origin_from_cog.size());
    for (size_t i = 0; i < msg.rotor_origin_from_cog.size(); i++) {
      model.rotor_origins_from_cog[i] =
          Eigen::Vector3d(msg.rotor_origin_from_cog[i].x,
                          msg.rotor_origin_from_cog[i].y,
                          msg.rotor_origin_from_cog[i].z);
    }
    for (size_t i = 0; i < msg.rotor_direction.size(); i++) {
      model.rotor_direction[static_cast<int>(i) + 1] = msg.rotor_direction[i];
    }
    model.mf_rate = msg.mf_rate;

    if (!model.valid(static_cast<int>(msg.rotor_direction.size()))) {
      ROS_WARN_THROTTLE(1.0,
                        "[UnifiedCtrl] Reject invalid ModuleModel msg id=%d mass=%.6f inertia_finite=%d rotors=%zu dirs=%zu mf_rate=%.6f",
                        msg.id, model.mass, model.inertia.allFinite(),
                        model.rotor_origins_from_cog.size(), model.rotor_direction.size(),
                        model.mf_rate);
      return;
    }

    unified_controller_->setModuleModelDescriptor(msg.id, model);
    ROS_INFO_THROTTLE(5.0,
                      "[UnifiedCtrl] Accepted ModuleModel msg id=%d mass=%.3f rotors=%zu dirs=%zu",
                      msg.id, msg.mass, msg.rotor_origin_from_cog.size(),
                      msg.rotor_direction.size());
  }

  void BeetleController::unifiedReferenceCallback(const beetle::UnifiedControlReference& msg)
  {
    Eigen::VectorXd wrench_acc = Eigen::VectorXd::Zero(6);
    wrench_acc(0) = msg.wrench_acc.force.x;
    wrench_acc(1) = msg.wrench_acc.force.y;
    wrench_acc(2) = msg.wrench_acc.force.z;
    wrench_acc(3) = msg.wrench_acc.torque.x;
    wrench_acc(4) = msg.wrench_acc.torque.y;
    wrench_acc(5) = msg.wrench_acc.torque.z;

    Eigen::VectorXd desired_wrench = Eigen::VectorXd::Zero(6);
    desired_wrench(0) = msg.desired_wrench.force.x;
    desired_wrench(1) = msg.desired_wrench.force.y;
    desired_wrench(2) = msg.desired_wrench.force.z;
    desired_wrench(3) = msg.desired_wrench.torque.x;
    desired_wrench(4) = msg.desired_wrench.torque.y;
    desired_wrench(5) = msg.desired_wrench.torque.z;
    Eigen::VectorXd desired_wrench_weights = Eigen::VectorXd::Zero(6);
    for (int i = 0; i < 6; ++i) {
      desired_wrench_weights(i) = msg.desired_wrench_weights[i];
    }
    Eigen::VectorXd observer_feedback_wrench = Eigen::VectorXd::Zero(6);
    observer_feedback_wrench(0) = msg.observer_feedback_wrench.force.x;
    observer_feedback_wrench(1) = msg.observer_feedback_wrench.force.y;
    observer_feedback_wrench(2) = msg.observer_feedback_wrench.force.z;
    observer_feedback_wrench(3) = msg.observer_feedback_wrench.torque.x;
    observer_feedback_wrench(4) = msg.observer_feedback_wrench.torque.y;
    observer_feedback_wrench(5) = msg.observer_feedback_wrench.torque.z;
    Eigen::VectorXd observer_feedback_wrench_weights = Eigen::VectorXd::Zero(6);
    for (int i = 0; i < 6; ++i) {
      observer_feedback_wrench_weights(i) = msg.observer_feedback_wrench_weights[i];
    }
    const double yaw_pid_raw = msg.yaw_pid_raw;

    // Phase B: cache leader's navigator setpoints for follower target derivation.
    tf::Vector3 leader_target_pos(msg.leader_target_pos.x,
                                  msg.leader_target_pos.y,
                                  msg.leader_target_pos.z);
    tf::Vector3 leader_target_vel(msg.leader_target_vel.x,
                                  msg.leader_target_vel.y,
                                  msg.leader_target_vel.z);
    tf::Vector3 leader_target_acc(msg.leader_target_acc.x,
                                  msg.leader_target_acc.y,
                                  msg.leader_target_acc.z);
    tf::Vector3 leader_target_rpy(msg.leader_target_rpy.x,
                                  msg.leader_target_rpy.y,
                                  msg.leader_target_rpy.z);
    tf::Vector3 leader_final_target_baselink_rpy(
        msg.leader_final_target_baselink_rpy.x,
        msg.leader_final_target_baselink_rpy.y,
        msg.leader_final_target_baselink_rpy.z);
    tf::Vector3 leader_target_omega(msg.leader_target_omega.x,
                                    msg.leader_target_omega.y,
                                    msg.leader_target_omega.z);
    tf::Vector3 leader_target_ang_acc(msg.leader_target_ang_acc.x,
                                      msg.leader_target_ang_acc.y,
                                      msg.leader_target_ang_acc.z);

    const ros::Time now = ros::Time::now();
    const double transport_age =
        msg.header.stamp.isZero() ? 0.0 : (now - msg.header.stamp).toSec();
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_reference_wrench_acc_ = wrench_acc;
      unified_reference_desired_wrench_ = desired_wrench;
      unified_reference_desired_wrench_weights_ = desired_wrench_weights;
      unified_reference_observer_feedback_wrench_ = observer_feedback_wrench;
      unified_reference_observer_feedback_wrench_weights_ =
          observer_feedback_wrench_weights;
      unified_reference_yaw_pid_raw_ = yaw_pid_raw;
      leader_target_pos_ = leader_target_pos;
      leader_target_vel_ = leader_target_vel;
      leader_target_acc_ = leader_target_acc;
      leader_target_rpy_ = leader_target_rpy;
      leader_final_target_baselink_rpy_ = leader_final_target_baselink_rpy;
      leader_target_omega_ = leader_target_omega;
      leader_target_ang_acc_ = leader_target_ang_acc;
      unified_cmd_received_ = true;
      unified_cmd_stamp_ = now;
    }

    ROS_DEBUG_THROTTLE(
        5.0,
        "[UnifiedCtrl Cmd] id=%d stage=ref_rx leader_id=%d age=%.4f "
        "wrench_z=%.3f pitch_alloc=%.3f yaw_raw=%.3f",
        beetle_navigator_->getMyID(),
        beetle_navigator_->getLeaderID(),
        transport_age,
        wrench_acc(2),
        wrench_acc(4),
        yaw_pid_raw);

    // Auto-latch: if this FOLLOWER receives a unified reference from the LEADER
    // but unified_control_mode_ is false (e.g. rosparam was overwritten by a
    // config reload or node restart), force-enable unified mode.
    // This prevents the dangerous scenario where the FOLLOWER silently runs
    // its independent controller while the LEADER expects unified coordination.
    if (!unified_control_mode_ &&
        beetle_navigator_->getModuleState() == FOLLOWER)
    {
      const int latch_navi_state = navigator_->getNaviState();
      const bool latch_allowed =
          !navigator_->getForceLandingFlag() &&
          (latch_navi_state == aerial_robot_navigation::HOVER_STATE ||
           latch_navi_state == aerial_robot_navigation::TAKEOFF_STATE);
      if (latch_allowed) {
        ROS_WARN("[UnifiedCtrl] FOLLOWER id=%d AUTO-LATCH: received unified reference "
                 "while unified_control_mode is false — forcing unified mode ON",
                 beetle_navigator_->getMyID());
        unified_control_mode_ = true;
        ros::NodeHandle control_nh(nh_, "controller");
        control_nh.setParam("unified_control_mode", true);
      } else {
        ROS_WARN_THROTTLE(1.0, "[UnifiedCtrl] FOLLOWER id=%d suppress callback auto-latch: "
                          "nav=%d force_landing=%d",
                          beetle_navigator_->getMyID(), latch_navi_state,
                          navigator_->getForceLandingFlag());
      }
    }
  }

  void BeetleController::sendCascadeSetup()
  {
    // LEADER-only: send torque allocation matrix inverse and P/I/D gains
    // to this module's spinal. This configures the spinal for 1000Hz
    // P+I+D attitude tracking using thrustGainMapping().
    //
    // v5 architecture: spinal owns the high-bandwidth P+D inner loop only.
    // I-term is integrated by PC's outer R/P PID and fed via target_wrench_acc(3,4).
    // Therefore roll_i / pitch_i sent to spinal are forced to 0 here, regardless
    // of the unified-mode YAML I gain (which IS used for the PC outer integrator).
    //
    // PC's outer roll/pitch PIDs are now ACTIVE in unified mode (mirrors beetle
    // independent mode with i_term_rp_calc_in_pc=true).
    //
    // Gains are read directly from unified_*_gains_ (not pid_controllers_).
    // This eliminates call-order dependency: sendCascadeSetup() always reads
    // the correct unified gains regardless of whether applyUnifiedGains() has
    // been called yet.
    //
    // NOTE: At mode-switch time, integrated_map_inv_rot_ may not be computed yet.
    // The one-shot logic inside computeUnifiedAllocation() will resend on first
    // successful computation. See cascade_alloc_sent_ flag.

    double roll_p  = unified_roll_gains_.p;
    double roll_i  = 0.0;  // v5: PC owns I; spinal P+D only
    double roll_d  = unified_roll_gains_.d;
    double pitch_p = unified_pitch_gains_.p;
    double pitch_i = 0.0;  // v5: PC owns I; spinal P+D only
    double pitch_d = unified_pitch_gains_.d;
    double yaw_d   = unified_yaw_gains_.d;

    // Cache gains for deferred one-shot resend (must be done BEFORE the attempt)
    unified_controller_->cacheCascadeGains(roll_p, roll_i, roll_d,
                                           pitch_p, pitch_i, pitch_d, yaw_d);

    // Attempt to send now. If matrix is not yet computed, skip gains too —
    // sending cascade gains with the old independent-mode allocation matrix
    // causes thrustGainMapping() to produce wrong per-motor gains (P5 fix).
    unified_controller_->updateFormationGeometry();
    bool matrix_sent = unified_controller_->sendTorqueAllocationMatrixInv();
    if (matrix_sent) {
      unified_controller_->sendCascadeGains(roll_p, roll_i, roll_d,
                                            pitch_p, pitch_i, pitch_d, yaw_d);
    } else {
      ROS_INFO("[UnifiedCtrl] Cascade setup: matrix not ready, deferring gains to one-shot");
    }

    // Publish gimbal_dof=1 to own spinal (LEADER).
    {
      std_msgs::UInt8 gimbal_dof_msg;
      gimbal_dof_msg.data = 1;
      gimbal_dof_pub_.publish(gimbal_dof_msg);
    }

    ROS_INFO("[UnifiedCtrl] Cascade setup (LEADER): local alloc_inv %s, local gains %s, "
             "(P_r=%.1f I_r=%.2f D_r=%.1f P_p=%.1f I_p=%.2f D_p=%.1f D_y=%.1f) own spinal + gimbal_dof=1",
             matrix_sent ? "SENT" : "DEFERRED", matrix_sent ? "SENT" : "DEFERRED",
             roll_p, roll_i, roll_d, pitch_p, pitch_i, pitch_d, yaw_d);
  }

  void BeetleController::sendFollowerCascadeSetup()
  {
    // Set gimbal_dof=1 on own spinal
    {
      std_msgs::UInt8 gimbal_dof_msg;
      gimbal_dof_msg.data = 1;
      gimbal_dof_pub_.publish(gimbal_dof_msg);
    }

    ROS_INFO("[UnifiedCtrl] Cascade setup (FOLLOWER id=%d): gimbal_dof=1 sent "
             "inside local one-shot before alloc_inv/gains",
             beetle_navigator_->getMyID());
  }

  void BeetleController::sendFollowerCascadeGains()
  {
    double roll_p  = unified_roll_gains_.p;
    double roll_i  = 0.0;  // v5: PC owns I; spinal P+D only
    double roll_d  = unified_roll_gains_.d;
    double pitch_p = unified_pitch_gains_.p;
    double pitch_i = 0.0;  // v5: PC owns I; spinal P+D only
    double pitch_d = unified_pitch_gains_.d;
    double yaw_d   = unified_yaw_gains_.d;

    spinal::RollPitchYawTerms rpy_gain_msg;
    rpy_gain_msg.motors.resize(1);  // torque-level path
    rpy_gain_msg.motors[0].roll_p  = static_cast<int16_t>(roll_p  * 1000);
    rpy_gain_msg.motors[0].roll_i  = static_cast<int16_t>(roll_i  * 1000);
    rpy_gain_msg.motors[0].roll_d  = static_cast<int16_t>(roll_d  * 1000);
    rpy_gain_msg.motors[0].pitch_p = static_cast<int16_t>(pitch_p * 1000);
    rpy_gain_msg.motors[0].pitch_i = static_cast<int16_t>(pitch_i * 1000);
    rpy_gain_msg.motors[0].pitch_d = static_cast<int16_t>(pitch_d * 1000);
    rpy_gain_msg.motors[0].yaw_d   = static_cast<int16_t>(yaw_d   * 1000);
    rpy_gain_pub_.publish(rpy_gain_msg);

    ROS_INFO("[UnifiedCtrl] FOLLOWER id=%d sent cascade gains "
             "(P_r=%.1f I_r=%.2f D_r=%.1f P_p=%.1f I_p=%.2f D_p=%.1f D_y=%.1f) to own spinal",
             beetle_navigator_->getMyID(),
             roll_p, roll_i, roll_d, pitch_p, pitch_i, pitch_d, yaw_d);
  }

  void BeetleController::applyUnifiedGains()
  {
    if (gains_switched_) return;  // already applied

    // Save current (independent) gains
    auto& roll_pid = pid_controllers_.at(ROLL);
    auto& pitch_pid = pid_controllers_.at(PITCH);
    auto& x_pid = pid_controllers_.at(X);
    auto& y_pid = pid_controllers_.at(Y);
    auto& z_pid = pid_controllers_.at(Z);
    auto& yaw_pid = pid_controllers_.at(YAW);
    saved_roll_gains_ = {roll_pid.getPGain(), roll_pid.getIGain(), roll_pid.getDGain(),
                         roll_pid.getLimitSum(), roll_pid.getLimitP(), roll_pid.getLimitI(), roll_pid.getLimitD(),
                         roll_pid.getErrDLpfCutoffFreq()};
    saved_pitch_gains_ = {pitch_pid.getPGain(), pitch_pid.getIGain(), pitch_pid.getDGain(),
                          pitch_pid.getLimitSum(), pitch_pid.getLimitP(), pitch_pid.getLimitI(), pitch_pid.getLimitD(),
                          pitch_pid.getErrDLpfCutoffFreq()};
    saved_xy_gains_ = {x_pid.getPGain(), x_pid.getIGain(), x_pid.getDGain(),
                       x_pid.getLimitSum(), x_pid.getLimitP(), x_pid.getLimitI(), x_pid.getLimitD(),
                       x_pid.getErrDLpfCutoffFreq()};
    saved_z_gains_ = {z_pid.getPGain(), z_pid.getIGain(), z_pid.getDGain(),
                      z_pid.getLimitSum(), z_pid.getLimitP(), z_pid.getLimitI(), z_pid.getLimitD(),
                      z_pid.getErrDLpfCutoffFreq()};
    saved_yaw_gains_ = {yaw_pid.getPGain(), yaw_pid.getIGain(), yaw_pid.getDGain(),
                        yaw_pid.getLimitSum(), yaw_pid.getLimitP(), yaw_pid.getLimitI(), yaw_pid.getLimitD(),
                        yaw_pid.getErrDLpfCutoffFreq()};

    // Apply unified (formation) gains.
    // Full P/I/D for roll/pitch: P+D are sent to each spinal for 1000Hz inner-loop
    // tracking via sendCascadeSetup(). The PC wrench only uses getITerm() for
    // roll/pitch, so having P/D here doesn't affect the PC wrench output — they
    // exist solely so sendCascadeSetup() can read from pid_controllers_ directly.
    roll_pid.setGains(unified_roll_gains_.p, unified_roll_gains_.i, unified_roll_gains_.d);
    roll_pid.setLimitSum(unified_roll_gains_.limit_sum);
    roll_pid.setLimitP(unified_roll_gains_.limit_p);
    roll_pid.setLimitI(unified_roll_gains_.limit_i);
    roll_pid.setLimitD(unified_roll_gains_.limit_d);

    pitch_pid.setGains(unified_pitch_gains_.p, unified_pitch_gains_.i, unified_pitch_gains_.d);
    pitch_pid.setLimitSum(unified_pitch_gains_.limit_sum);
    pitch_pid.setLimitP(unified_pitch_gains_.limit_p);
    pitch_pid.setLimitI(unified_pitch_gains_.limit_i);
    pitch_pid.setLimitD(unified_pitch_gains_.limit_d);

    // Apply unified XY gains
    x_pid.setGains(unified_xy_gains_.p, unified_xy_gains_.i, unified_xy_gains_.d);
    x_pid.setLimitSum(unified_xy_gains_.limit_sum);
    x_pid.setLimitP(unified_xy_gains_.limit_p);
    x_pid.setLimitI(unified_xy_gains_.limit_i);
    x_pid.setLimitD(unified_xy_gains_.limit_d);
    y_pid.setGains(unified_xy_gains_.p, unified_xy_gains_.i, unified_xy_gains_.d);
    y_pid.setLimitSum(unified_xy_gains_.limit_sum);
    y_pid.setLimitP(unified_xy_gains_.limit_p);
    y_pid.setLimitI(unified_xy_gains_.limit_i);
    y_pid.setLimitD(unified_xy_gains_.limit_d);

    // Apply unified D-term LPF cutoff if configured (0 = keep existing)
    if (unified_xy_gains_.err_d_lpf_cutoff_freq > 0.0) {
      x_pid.setErrDLpfCutoffFreq(unified_xy_gains_.err_d_lpf_cutoff_freq);
      y_pid.setErrDLpfCutoffFreq(unified_xy_gains_.err_d_lpf_cutoff_freq);
    }

    // Apply unified Z gains
    z_pid.setGains(unified_z_gains_.p, unified_z_gains_.i, unified_z_gains_.d);
    z_pid.setLimitSum(unified_z_gains_.limit_sum);
    z_pid.setLimitP(unified_z_gains_.limit_p);
    z_pid.setLimitI(unified_z_gains_.limit_i);
    z_pid.setLimitD(unified_z_gains_.limit_d);

    // Apply unified Yaw gains (full P+I+D on PC)
    yaw_pid.setGains(unified_yaw_gains_.p, unified_yaw_gains_.i, unified_yaw_gains_.d);
    yaw_pid.setLimitSum(unified_yaw_gains_.limit_sum);
    yaw_pid.setLimitP(unified_yaw_gains_.limit_p);
    yaw_pid.setLimitI(unified_yaw_gains_.limit_i);
    yaw_pid.setLimitD(unified_yaw_gains_.limit_d);

    gains_switched_ = true;
    ROS_INFO("[UnifiedCtrl] Applied unified gains: roll P=%.1f I=%.1f D=%.1f, pitch P=%.1f I=%.1f D=%.1f, "
             "xy P=%.1f I=%.1f D=%.1f, z P=%.1f I=%.1f D=%.1f, yaw P=%.1f I=%.1f D=%.1f",
             unified_roll_gains_.p, unified_roll_gains_.i, unified_roll_gains_.d,
             unified_pitch_gains_.p, unified_pitch_gains_.i, unified_pitch_gains_.d,
             unified_xy_gains_.p, unified_xy_gains_.i, unified_xy_gains_.d,
             unified_z_gains_.p, unified_z_gains_.i, unified_z_gains_.d,
             unified_yaw_gains_.p, unified_yaw_gains_.i, unified_yaw_gains_.d);
  }

  void BeetleController::restoreIndependentGains()
  {
    if (!gains_switched_) return;  // nothing to restore

    auto& roll_pid = pid_controllers_.at(ROLL);
    auto& pitch_pid = pid_controllers_.at(PITCH);
    auto& x_pid = pid_controllers_.at(X);
    auto& y_pid = pid_controllers_.at(Y);
    auto& z_pid = pid_controllers_.at(Z);
    auto& yaw_pid = pid_controllers_.at(YAW);

    roll_pid.setGains(saved_roll_gains_.p, saved_roll_gains_.i, saved_roll_gains_.d);
    roll_pid.setLimitSum(saved_roll_gains_.limit_sum);
    roll_pid.setLimitP(saved_roll_gains_.limit_p);
    roll_pid.setLimitI(saved_roll_gains_.limit_i);
    roll_pid.setLimitD(saved_roll_gains_.limit_d);

    pitch_pid.setGains(saved_pitch_gains_.p, saved_pitch_gains_.i, saved_pitch_gains_.d);
    pitch_pid.setLimitSum(saved_pitch_gains_.limit_sum);
    pitch_pid.setLimitP(saved_pitch_gains_.limit_p);
    pitch_pid.setLimitI(saved_pitch_gains_.limit_i);
    pitch_pid.setLimitD(saved_pitch_gains_.limit_d);

    // Restore independent XY gains
    x_pid.setGains(saved_xy_gains_.p, saved_xy_gains_.i, saved_xy_gains_.d);
    x_pid.setLimitSum(saved_xy_gains_.limit_sum);
    x_pid.setLimitP(saved_xy_gains_.limit_p);
    x_pid.setLimitI(saved_xy_gains_.limit_i);
    x_pid.setLimitD(saved_xy_gains_.limit_d);
    y_pid.setGains(saved_xy_gains_.p, saved_xy_gains_.i, saved_xy_gains_.d);
    y_pid.setLimitSum(saved_xy_gains_.limit_sum);
    y_pid.setLimitP(saved_xy_gains_.limit_p);
    y_pid.setLimitI(saved_xy_gains_.limit_i);
    y_pid.setLimitD(saved_xy_gains_.limit_d);
    x_pid.setErrDLpfCutoffFreq(saved_xy_gains_.err_d_lpf_cutoff_freq);
    y_pid.setErrDLpfCutoffFreq(saved_xy_gains_.err_d_lpf_cutoff_freq);

    // Restore independent Z gains
    z_pid.setGains(saved_z_gains_.p, saved_z_gains_.i, saved_z_gains_.d);
    z_pid.setLimitSum(saved_z_gains_.limit_sum);
    z_pid.setLimitP(saved_z_gains_.limit_p);
    z_pid.setLimitI(saved_z_gains_.limit_i);
    z_pid.setLimitD(saved_z_gains_.limit_d);

    // Restore independent Yaw gains
    yaw_pid.setGains(saved_yaw_gains_.p, saved_yaw_gains_.i, saved_yaw_gains_.d);
    yaw_pid.setLimitSum(saved_yaw_gains_.limit_sum);
    yaw_pid.setLimitP(saved_yaw_gains_.limit_p);
    yaw_pid.setLimitI(saved_yaw_gains_.limit_i);
    yaw_pid.setLimitD(saved_yaw_gains_.limit_d);

    gains_switched_ = false;
    ROS_INFO("[UnifiedCtrl] Restored independent gains: pitch P=%.1f D=%.1f, xy P=%.1f D=%.1f, z P=%.1f D=%.1f, yaw P=%.1f D=%.1f",
             saved_pitch_gains_.p, saved_pitch_gains_.d,
             saved_xy_gains_.p, saved_xy_gains_.d,
             saved_z_gains_.p, saved_z_gains_.d,
             saved_yaw_gains_.p, saved_yaw_gains_.d);
  }

  void BeetleController::cfgUnifiedPidCallback(aerial_robot_control::PIDConfig &config, uint32_t level, std::vector<int> controller_indices, AxisGainSet& gain_set)
  {
    using Levels = aerial_robot_msgs::DynamicReconfigureLevels;
    if(!config.pid_control_flag) return;

    switch(level)
      {
      case Levels::RECONFIGURE_P_GAIN:
        gain_set.p = config.p_gain;
        break;
      case Levels::RECONFIGURE_I_GAIN:
        gain_set.i = config.i_gain;
        break;
      case Levels::RECONFIGURE_D_GAIN:
        gain_set.d = config.d_gain;
        break;
      default:
        return;
      }

    // If unified mode is active, push the new gain to live pid_controllers_ immediately
    if (gains_switched_)
      {
        for (const auto& index : controller_indices)
          {
            switch(level)
              {
              case Levels::RECONFIGURE_P_GAIN:
                pid_controllers_.at(index).setPGain(config.p_gain);
                break;
              case Levels::RECONFIGURE_I_GAIN:
                pid_controllers_.at(index).setIGain(config.i_gain);
                break;
              case Levels::RECONFIGURE_D_GAIN:
                pid_controllers_.at(index).setDGain(config.d_gain);
                break;
              }
            ROS_INFO_STREAM("[UnifiedCtrl] change unified gain for controller '" << pid_controllers_.at(index).getName() << "'");
          }

        // Resend P/D gains when unified roll/pitch/yaw gains change. Followers
        // keep the same matrix-first ordering via their local one-shot path.
        if (level == Levels::RECONFIGURE_P_GAIN || level == Levels::RECONFIGURE_D_GAIN) {
          if (unified_controller_) {
            if (beetle_navigator_->getModuleState() == FOLLOWER) {
              local_unified_cascade_setup_sent_ = false;
              ROS_INFO("[UnifiedCtrl] Marked follower local cascade setup dirty after dynreconf P/D change");
            } else {
              sendCascadeSetup();
              ROS_INFO("[UnifiedCtrl] Resent cascade gains to Spinals after dynreconf P/D change");
            }
          }
        }
      }
  }

  void BeetleController::calcInteractionWrench()
  {
    std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);

    /* 1. Legacy leader-follower task-share subtraction.
     *
     *    est_residual_list_[i] = est_wrench_list_[i] - est_wrench_task_list_[i]
     *
     *    est_wrench_task_list_ is a command-side task share, while the momentum
     *    observer uses the PC-side module allocation-model wrench as its known
     *    input, not this command-side task share.
     *    It is therefore not a valid observer-output prediction for unified
     *    internal-force control. Unified mode no longer calls this function;
     *    this calculation is retained only to preserve legacy LF behaviour.
     */
    std::map<int, bool> assembly_flag = beetle_navigator_->getAssemblyFlags();
    const int max_modules_num = beetle_navigator_->getMaxModuleNum();
    const int my_id = beetle_navigator_->getMyID();
    const int leader_id = beetle_navigator_->getLeaderID();
    auto zeroWrench = []() -> Eigen::VectorXd {
      return Eigen::VectorXd::Zero(6);
    };
    auto isAssembled = [&](int id) {
      if (id <= 0 || id > max_modules_num) return false;
      const auto it = assembly_flag.find(id);
      return it != assembly_flag.end() && it->second;
    };
    auto getWrenchOrZero = [&](const std::map<int, Eigen::VectorXd>& wrench_map,
                               int id) -> Eigen::VectorXd {
      const auto it = wrench_map.find(id);
      if (it != wrench_map.end() && it->second.size() == 6 &&
          it->second.allFinite()) {
        return it->second;
      }
      return zeroWrench();
    };
    const double now = ros::Time::now().toSec();
    const bool task_prediction_active =
        formation_desired_wrench_timestamp_ > 0.0 &&
        (desired_wrench_timeout_ <= 0.0 ||
         now - formation_desired_wrench_timestamp_ <= desired_wrench_timeout_);
    int module_num = 0;
    Eigen::VectorXd W_sum = Eigen::VectorXd::Zero(6);
    for(int i = 1; i <= max_modules_num; i++){
      if(isAssembled(i)){
        Eigen::VectorXd y_task = getWrenchOrZero(est_wrench_task_list_, i);
        if (!task_prediction_active) y_task = Eigen::VectorXd::Zero(6);
        Eigen::VectorXd residual = getWrenchOrZero(est_wrench_list_, i) - y_task;
        est_residual_list_[i] = residual;
        W_sum += residual;
        module_num ++;
      }else{
        est_residual_list_[i] = Eigen::VectorXd::Zero(6);
      }
    }

    if(!module_num) return;
    Eigen::VectorXd W_w = W_sum / module_num;
    geometry_msgs::WrenchStamped wrench_msg;
    wrench_msg.header.stamp.fromSec(estimator_->getImuLatestTimeStamp());
    wrench_msg.wrench.force.x = W_w(0);
    wrench_msg.wrench.force.y = W_w(1);
    wrench_msg.wrench.force.z = W_w(2);
    wrench_msg.wrench.torque.x = W_w(3);
    wrench_msg.wrench.torque.y = W_w(4);
    wrench_msg.wrench.torque.z = W_w(5);
    whole_external_wrench_pub_.publish(wrench_msg);

    /* 2. Legacy recursion on the task-share-subtracted residual. */
    Eigen::VectorXd left_inter_wrench = Eigen::VectorXd::Zero(6);
    for(int i = 1; i <= max_modules_num; i++){
      if(isAssembled(i)){
        Eigen::VectorXd right_inter_wrench =
            getWrenchOrZero(est_residual_list_, i) - W_w + left_inter_wrench;
        inter_wrench_list_[i] = right_inter_wrench;
        left_inter_wrench = right_inter_wrench;
      }else{
        inter_wrench_list_[i] = Eigen::VectorXd::Zero(6);
      }
    }
    const Eigen::VectorXd my_inter_wrench =
        getWrenchOrZero(inter_wrench_list_, my_id);
    wrench_msg.wrench.force.x = my_inter_wrench(0);
    wrench_msg.wrench.force.y = my_inter_wrench(1);
    wrench_msg.wrench.force.z = my_inter_wrench(2);
    wrench_msg.wrench.torque.x = my_inter_wrench(3);
    wrench_msg.wrench.torque.y = my_inter_wrench(4);
    wrench_msg.wrench.torque.z = my_inter_wrench(5);
    internal_wrench_pub_.publish(wrench_msg);

    /* 2b. [Step D'] Leader-only diagnostic: pairwise disagreement of
     *     per-module inter wrenches. PURE OBSERVATION — does not affect
     *     control. Useful to detect divergent observer states between
     *     modules (model error, drift, comm dropout). */
    bool is_diag_leader = (my_id == leader_id);
    double max_f = 0.0, max_t = 0.0;
    double rms_f = 0.0, rms_t = 0.0;
    int n_pairs = 0;
    if (is_diag_leader) {
      std::vector<int> active_ids;
      for (int i = 1; i <= max_modules_num; i++) {
        if (isAssembled(i) && getWrenchOrZero(inter_wrench_list_, i).size() == 6) {
          active_ids.push_back(i);
        }
      }
      double sum_f2 = 0.0, sum_t2 = 0.0;
      for (size_t a = 0; a < active_ids.size(); ++a) {
        for (size_t b = a + 1; b < active_ids.size(); ++b) {
          Eigen::VectorXd diff =
              getWrenchOrZero(inter_wrench_list_, active_ids[a]) -
              getWrenchOrZero(inter_wrench_list_, active_ids[b]);
          double nf = diff.head(3).norm();
          double nt = diff.tail(3).norm();
          if (nf > max_f) max_f = nf;
          if (nt > max_t) max_t = nt;
          sum_f2 += nf * nf;
          sum_t2 += nt * nt;
          n_pairs++;
        }
      }
      rms_f = (n_pairs > 0) ? std::sqrt(sum_f2 / n_pairs) : 0.0;
      rms_t = (n_pairs > 0) ? std::sqrt(sum_t2 / n_pairs) : 0.0;
      std_msgs::Float32MultiArray diag_msg;
      diag_msg.data.resize(4);
      diag_msg.data[0] = static_cast<float>(max_f);
      diag_msg.data[1] = static_cast<float>(max_t);
      diag_msg.data[2] = static_cast<float>(rms_f);
      diag_msg.data[3] = static_cast<float>(rms_t);
      inter_disagreement_pub_.publish(diag_msg);
    }
    /* 3. Compute the cumulative wrench_comp_list_[i] for the LF cascade. */
    /* 3.1. process from leader to left*/
    Eigen::VectorXd wrench_comp_sum_left = Eigen::VectorXd::Zero(6);
    for(int i = leader_id-1; i > 0; i--){
      if(isAssembled(i)){
        wrench_comp_sum_left += getWrenchOrZero(inter_wrench_list_, i);
        wrench_comp_list_[i] = wrench_comp_sum_left;
      }else{
        wrench_comp_list_[i] = Eigen::VectorXd::Zero(6);
      }
    }
    /* 3.2. process from leader to right*/
    int left_module_id = leader_id;
    Eigen::VectorXd wrench_comp_sum_right = Eigen::VectorXd::Zero(6);
    for(int i = leader_id+1; i <= max_modules_num; i++){
      if(isAssembled(i)){
        wrench_comp_sum_right += -getWrenchOrZero(inter_wrench_list_, left_module_id);
        wrench_comp_list_[i] = wrench_comp_sum_right;
        left_module_id = i;
      }else{
        wrench_comp_list_[i] = Eigen::VectorXd::Zero(6);
      }
    }

  }

  void BeetleController::rosParamInit()
  {
    GimbalrotorController::rosParamInit();
    ros::NodeHandle control_nh(nh_, "controller");
    getParam<bool>(control_nh, "pd_wrench_comp_mode", pd_wrench_comp_mode_, false);
    getParam<double>(control_nh, "desired_wrench_timeout", desired_wrench_timeout_, 0.5);
    getParam<double>(control_nh, "module_observer_spatial_sum_timeout",
                     module_observer_spatial_sum_timeout_, 0.35);
    module_observer_spatial_sum_timeout_ =
        std::max(0.0, module_observer_spatial_sum_timeout_);

    double external_force_upper_limit, external_force_lower_limit, external_torque_upper_limit, external_torque_lower_limit;
    getParam<double>(control_nh, "external_force_upper_limit", external_force_upper_limit, 0.5);
    getParam<double>(control_nh, "external_force_lower_limit", external_force_lower_limit, -0.5);
    getParam<double>(control_nh, "external_torque_upper_limit", external_torque_upper_limit, 0.01);
    getParam<double>(control_nh, "external_torque_lower_limit", external_torque_lower_limit, -0.01);
    external_wrench_upper_limit_.head(3) = Eigen::Vector3d::Constant(external_force_upper_limit);
    external_wrench_upper_limit_.tail(3) = Eigen::Vector3d::Constant(external_torque_upper_limit);
    external_wrench_lower_limit_.head(3) = Eigen::Vector3d::Constant(external_force_lower_limit);
    external_wrench_lower_limit_.tail(3) = Eigen::Vector3d::Constant(external_torque_lower_limit);
    ROS_INFO_STREAM("upper limit of external wrench : "<<external_wrench_upper_limit_.transpose());
    ROS_INFO_STREAM("lower limit of external wrench : "<<external_wrench_lower_limit_.transpose());

    getParam<double>(control_nh, "comp_term_update_freq", comp_term_update_freq_, 10);

    ros::NodeHandle wrench_nh(control_nh, "wrench_comp");
    getParam<double>(wrench_nh, "p_gain", wrench_comp_p_gain_, 0.1);
    getParam<double>(wrench_nh, "i_gain", wrench_comp_i_gain_, 0.005);
    getParam<double>(wrench_nh, "d_gain", wrench_comp_d_gain_, 0.07);

    getParam<bool>(control_nh, "unified_control_mode", unified_control_mode_, false);

    getParam<bool>(control_nh, "yaw_in_allocation", yaw_in_allocation_, false);

    getParam<int>(control_nh, "unified_reference_warmup_frames", unified_reference_warmup_frames_, 20);
    unified_reference_warmup_frames_ = std::max(0, unified_reference_warmup_frames_);
    getParam<double>(control_nh, "unified_reference_timeout", unified_reference_timeout_, 0.8);
    unified_reference_timeout_ = std::max(0.0, unified_reference_timeout_);
    getParam<bool>(control_nh, "unified_peer_stall_guard",
                   unified_peer_stall_guard_, true);
    getParam<double>(control_nh, "unified_peer_heartbeat_timeout",
                     unified_peer_heartbeat_timeout_, 0.8);
    unified_peer_heartbeat_timeout_ =
        std::max(0.0, unified_peer_heartbeat_timeout_);
    getParam<bool>(control_nh, "unified_external_wrench_feedback",
                   unified_external_wrench_feedback_, false);
    getParam<double>(control_nh, "unified_external_wrench_feedback_gain",
                     unified_external_wrench_feedback_gain_, 0.3);
    unified_external_wrench_feedback_gain_ =
        std::min(1.0, std::max(0.0, unified_external_wrench_feedback_gain_));
    getParam<double>(control_nh, "unified_external_wrench_feedback_task_weight",
                     unified_external_wrench_feedback_task_weight_, 0.05);
    unified_external_wrench_feedback_task_weight_ =
        std::max(0.0, unified_external_wrench_feedback_task_weight_);
    getParam<double>(control_nh, "unified_external_wrench_feedback_settle_pos",
                     unified_external_wrench_feedback_settle_pos_, 0.08);
    unified_external_wrench_feedback_settle_pos_ =
        std::max(0.0, unified_external_wrench_feedback_settle_pos_);
    getParam<double>(control_nh, "unified_external_wrench_feedback_settle_vel",
                     unified_external_wrench_feedback_settle_vel_, 0.12);
    unified_external_wrench_feedback_settle_vel_ =
        std::max(0.0, unified_external_wrench_feedback_settle_vel_);
    getParam<double>(control_nh, "unified_torque_allocation_matrix_inv_pub_interval",
                     unified_torque_alloc_inv_pub_interval_, 0.05);
    unified_torque_alloc_inv_pub_interval_ =
        std::max(0.0, unified_torque_alloc_inv_pub_interval_);
    getParam<bool>(control_nh, "unified_towing_debug_log",
                   unified_towing_debug_log_, true);
    getParam<double>(control_nh, "unified_towing_debug_log_period",
                     unified_towing_debug_log_period_, 1.0);
    unified_towing_debug_log_period_ =
        std::max(0.1, unified_towing_debug_log_period_);
    getParam<bool>(control_nh, "unified_command_stall_debug",
                   unified_command_stall_debug_, true);
    getParam<double>(control_nh, "unified_command_stall_warn_gap",
                     unified_command_stall_warn_gap_, 0.30);
    unified_command_stall_warn_gap_ =
        std::max(0.03, unified_command_stall_warn_gap_);
    getParam<double>(control_nh, "unified_command_stall_trace_gap",
                     unified_command_stall_trace_gap_, 0.20);
    unified_command_stall_trace_gap_ =
        std::max(0.03, unified_command_stall_trace_gap_);
    getParam<double>(control_nh, "unified_command_stall_trace_duration",
                     unified_command_stall_trace_duration_, 0.25);
    unified_command_stall_trace_duration_ =
        std::max(0.0, unified_command_stall_trace_duration_);
    getParam<double>(control_nh, "unified_heartbeat_pub_interval",
                     unified_heartbeat_pub_interval_, 0.2);
    if (unified_heartbeat_pub_interval_ > 0.0) {
      unified_heartbeat_pub_interval_ =
          std::max(0.05, unified_heartbeat_pub_interval_);
    }
    // Load unified-mode PID gains for roll/pitch.
    // Full P/I/D: P+D are sent to each module's spinal for 1000Hz inner-loop tracking.
    // I-term is retained on PC for slow formation-level bias correction.
    ros::NodeHandle u_roll_nh(control_nh, "unified_roll");
    getParam<double>(u_roll_nh, "p_gain", unified_roll_gains_.p, 8.0);
    getParam<double>(u_roll_nh, "i_gain", unified_roll_gains_.i, 1.0);
    getParam<double>(u_roll_nh, "d_gain", unified_roll_gains_.d, 5.0);
    getParam<double>(u_roll_nh, "limit_sum", unified_roll_gains_.limit_sum, 50.0);
    getParam<double>(u_roll_nh, "limit_p", unified_roll_gains_.limit_p, 20.0);
    getParam<double>(u_roll_nh, "limit_i", unified_roll_gains_.limit_i, 10.0);
    getParam<double>(u_roll_nh, "limit_d", unified_roll_gains_.limit_d, 20.0);

    ros::NodeHandle u_pitch_nh(control_nh, "unified_pitch");
    getParam<double>(u_pitch_nh, "p_gain", unified_pitch_gains_.p, 8.0);
    getParam<double>(u_pitch_nh, "i_gain", unified_pitch_gains_.i, 1.0);
    getParam<double>(u_pitch_nh, "d_gain", unified_pitch_gains_.d, 5.0);
    getParam<double>(u_pitch_nh, "limit_sum", unified_pitch_gains_.limit_sum, 50.0);
    getParam<double>(u_pitch_nh, "limit_p", unified_pitch_gains_.limit_p, 20.0);
    getParam<double>(u_pitch_nh, "limit_i", unified_pitch_gains_.limit_i, 10.0);
    getParam<double>(u_pitch_nh, "limit_d", unified_pitch_gains_.limit_d, 20.0);

    // Load unified-mode PID gains for XY and Z (used when formation is assembled)
    ros::NodeHandle u_xy_nh(control_nh, "unified_xy");
    getParam<double>(u_xy_nh, "p_gain", unified_xy_gains_.p, 2.0);
    getParam<double>(u_xy_nh, "i_gain", unified_xy_gains_.i, 0.2);
    getParam<double>(u_xy_nh, "d_gain", unified_xy_gains_.d, 2.5);
    getParam<double>(u_xy_nh, "limit_sum", unified_xy_gains_.limit_sum, 8.0);
    getParam<double>(u_xy_nh, "limit_p", unified_xy_gains_.limit_p, 12.0);
    getParam<double>(u_xy_nh, "limit_i", unified_xy_gains_.limit_i, 8.0);
    getParam<double>(u_xy_nh, "limit_d", unified_xy_gains_.limit_d, 12.0);
    getParam<double>(u_xy_nh, "err_d_lpf_cutoff_freq", unified_xy_gains_.err_d_lpf_cutoff_freq, 0.0);

    ros::NodeHandle u_z_nh(control_nh, "unified_z");
    getParam<double>(u_z_nh, "p_gain", unified_z_gains_.p, 5.0);
    getParam<double>(u_z_nh, "i_gain", unified_z_gains_.i, 1.0);
    getParam<double>(u_z_nh, "d_gain", unified_z_gains_.d, 2.0);
    getParam<double>(u_z_nh, "limit_sum", unified_z_gains_.limit_sum, 25.0);
    getParam<double>(u_z_nh, "limit_p", unified_z_gains_.limit_p, 25.0);
    getParam<double>(u_z_nh, "limit_i", unified_z_gains_.limit_i, 20.0);
    getParam<double>(u_z_nh, "limit_d", unified_z_gains_.limit_d, 25.0);

    // Load unified-mode yaw PID gains (full P+I+D on PC side)
    ros::NodeHandle u_yaw_nh(control_nh, "unified_yaw");
    getParam<double>(u_yaw_nh, "p_gain", unified_yaw_gains_.p, 15.0);
    getParam<double>(u_yaw_nh, "i_gain", unified_yaw_gains_.i, 1.0);
    getParam<double>(u_yaw_nh, "d_gain", unified_yaw_gains_.d, 10.0);
    getParam<double>(u_yaw_nh, "limit_sum", unified_yaw_gains_.limit_sum, 20.0);
    getParam<double>(u_yaw_nh, "limit_p", unified_yaw_gains_.limit_p, 20.0);
    getParam<double>(u_yaw_nh, "limit_i", unified_yaw_gains_.limit_i, 5.0);
    getParam<double>(u_yaw_nh, "limit_d", unified_yaw_gains_.limit_d, 20.0);

  }

  void BeetleController::externalWrenchEstimate()
  {
    // The single-module observer remains available for external-wrench topics
    // and diagnostics. In unified mode its known input is the existing PC-side
    // module allocation-model wrench.
    const Eigen::VectorXd target_wrench_acc_cog = getTargetWrenchAccCog();

    if(navigator_->getNaviState() != aerial_robot_navigation::HOVER_STATE &&
       navigator_->getNaviState() != aerial_robot_navigation::TAKEOFF_STATE &&
       navigator_->getNaviState() != aerial_robot_navigation:: LAND_STATE)
      {
        prev_est_wrench_timestamp_ = 0;
        integrate_term_ = Eigen::VectorXd::Zero(6);
        return;
      }else if(target_wrench_acc_cog.size() == 0){
        ROS_WARN("Target wrench value for wrench estimation is not setted.");
        prev_est_wrench_timestamp_ = 0;
        integrate_term_ = Eigen::VectorXd::Zero(6);
        return;
      }

    Eigen::Vector3d vel_w, omega_cog; // workaround: use the filtered value
    auto imu_handler = boost::dynamic_pointer_cast<sensor_plugin::Imu>(estimator_->getImuHandler(0));
    tf::vectorTFToEigen(imu_handler->getFilteredVelCog(), vel_w);
    tf::vectorTFToEigen(imu_handler->getFilteredOmegaCog(), omega_cog);
    Eigen::Matrix3d cog_rot;
    tf::matrixTFToEigen(estimator_->getOrientation(Frame::COG, estimate_mode_), cog_rot);

    Eigen::Matrix3d inertia = robot_model_->getInertia<Eigen::Matrix3d>();
    double mass = robot_model_->getMass();

    Eigen::VectorXd sum_momentum = Eigen::VectorXd::Zero(6);
    sum_momentum.head(3) = mass * vel_w;
    sum_momentum.tail(3) = inertia * omega_cog;

    Eigen::VectorXd target_wrench_cog = Eigen::VectorXd::Zero(6);
    bool use_allocated_module_wrench = false;
    const int my_id = beetle_navigator_->getMyID();
    if (unified_control_mode_ && unified_controller_) {
      use_allocated_module_wrench =
          unified_controller_->getAllocatedModuleWrenchCog(
              my_id, target_wrench_cog);
    }
    if (!use_allocated_module_wrench) {
      target_wrench_cog.head(3) = mass * target_wrench_acc_cog.head(3);
      target_wrench_cog.tail(3) = inertia * target_wrench_acc_cog.tail(3);
    }

    Eigen::MatrixXd J_t = Eigen::MatrixXd::Identity(6,6);
    J_t.topLeftCorner(3,3) = cog_rot;

    Eigen::VectorXd N = mass * robot_model_->getGravity();
    N.tail(3) = aerial_robot_model::skew(omega_cog) * (inertia * omega_cog);

    if(prev_est_wrench_timestamp_ == 0)
      {
        prev_est_wrench_timestamp_ = ros::Time::now().toSec();
        init_sum_momentum_ = sum_momentum; // not good
      }

    double dt = ros::Time::now().toSec() - prev_est_wrench_timestamp_;

    integrate_term_ += (J_t * target_wrench_cog - N + est_external_wrench_) * dt;

    est_external_wrench_ = momentum_observer_matrix_ * (sum_momentum - init_sum_momentum_ - integrate_term_);

    Eigen::VectorXd est_external_wrench_cog = est_external_wrench_;
    est_external_wrench_cog.head(3) = cog_rot.inverse() * est_external_wrench_.head(3);

    geometry_msgs::WrenchStamped wrench_msg;
    wrench_msg.header.stamp.fromSec(estimator_->getImuLatestTimeStamp());
    wrench_msg.header.frame_id =
        beetle_navigator_->getMyName() +
        std::to_string(beetle_navigator_->getMyID()) + "/cog";
    wrench_msg.wrench.force.x = est_external_wrench_cog(0);
    wrench_msg.wrench.force.y = est_external_wrench_cog(1);
    wrench_msg.wrench.force.z = est_external_wrench_cog(2);
    wrench_msg.wrench.torque.x = est_external_wrench_cog(3);
    wrench_msg.wrench.torque.y = est_external_wrench_cog(4);
    wrench_msg.wrench.torque.z = est_external_wrench_cog(5);
    estimate_external_wrench_pub_.publish(wrench_msg);

    beetle::TaggedWrench tagged_wrench;
    tagged_wrench.index = beetle_navigator_->getMyID();
    tagged_wrench.wrench = wrench_msg;
    tagged_external_wrench_pub_.publish(tagged_wrench);

    // Synchronous self-update: write our own observer result directly into
    // est_wrench_list_ so calcInteractionWrench() never reads a stale (or
    // zero) entry for this module within the same control tick. The cross-
    // module entries still arrive via estExternalWrenchCallback. Frame is
    // CoG (matches what the publish carries and what callbacks store).
    {
      std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
      est_wrench_list_[my_id] = est_external_wrench_cog;
      est_wrench_receipt_stamps_[my_id] = ros::Time::now().toSec();
      est_wrench_frame_ids_[my_id] = wrench_msg.header.frame_id;
    }

    prev_est_wrench_timestamp_ = ros::Time::now().toSec();
  }

  void BeetleController::estExternalWrenchCallback(const beetle::TaggedWrench & msg)
  {
    int id = msg.index;
    geometry_msgs::Wrench wrench_msg = msg.wrench.wrench;
    double time_stamp = msg.wrench.header.stamp.toSec();
    Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
    wrench(0) =  wrench_msg.force.x;
    wrench(1) =  wrench_msg.force.y;
    wrench(2) =  wrench_msg.force.z;
    wrench(3) =  wrench_msg.torque.x;
    wrench(4) =  wrench_msg.torque.y;
    wrench(5) =  wrench_msg.torque.z;
    std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
    est_wrench_list_[id] = wrench;
    est_wrench_receipt_stamps_[id] = ros::Time::now().toSec();
    est_wrench_frame_ids_[id] = msg.wrench.header.frame_id;
  }

  bool BeetleController::computeFormationSpatialWrenchSum(
      const std::map<int, Eigen::VectorXd>& module_wrenches,
      const std::map<int, double>& receipt_stamps,
      const std::map<int, std::string>& frame_ids,
      Eigen::VectorXd& formation_wrench,
      std::string& status) const
  {
    formation_wrench = Eigen::VectorXd::Zero(6);
    if (!unified_controller_ || !beetle_navigator_) {
      status = "unavailable:controller_not_initialized";
      return false;
    }

    const std::vector<int> assembled_ids = beetle_navigator_->getAssemblyIds();
    if (assembled_ids.empty()) {
      status = "unavailable:no_assembled_modules";
      return false;
    }

    const int leader_id = beetle_navigator_->getLeaderID();
    const std::string frame_prefix = beetle_navigator_->getMyName();
    const std::string leader_cog_frame =
        frame_prefix + std::to_string(leader_id) + "/cog";
    const Eigen::Matrix3d cog_from_body =
        robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();
    const Eigen::Vector3d formation_cog_body =
        unified_controller_->getFormationCogOffset();
    const double now = ros::Time::now().toSec();

    for (int module_id : assembled_ids) {
      //add
      BeetleUnifiedController::ModuleModelDescriptor model;
      if (!unified_controller_->getModuleModelDescriptor(module_id, model)) {
	status = "unavailable:missing_model_" +
	  std::to_string(module_id);
	formation_wrench.setZero();
	return false;
      }
      if (model.is_passive) continue;
      
      const auto wrench_it = module_wrenches.find(module_id);
      const auto stamp_it = receipt_stamps.find(module_id);
      const auto frame_it = frame_ids.find(module_id);
      if (wrench_it == module_wrenches.end() ||
          stamp_it == receipt_stamps.end() ||
          frame_it == frame_ids.end()) {
        status = "unavailable:missing_module_" + std::to_string(module_id);
        formation_wrench.setZero();
        return false;
      }
      const double age = now - stamp_it->second;
      if (stamp_it->second < 0.0 || age < 0.0 ||
          (module_observer_spatial_sum_timeout_ > 0.0 &&
           age > module_observer_spatial_sum_timeout_)) {
        status = "unavailable:stale_module_" + std::to_string(module_id);
        formation_wrench.setZero();
        return false;
      }

      const std::string module_cog_frame =
          frame_prefix + std::to_string(module_id) + "/cog";
      if (frame_it->second != module_cog_frame) {
        status = "unavailable:frame_module_" + std::to_string(module_id) +
            ":" + frame_it->second;
        formation_wrench.setZero();
        return false;
      }
      if (wrench_it->second.size() != 6 ||
          !wrench_it->second.allFinite()) {
        status = "unavailable:invalid_module_" + std::to_string(module_id);
        formation_wrench.setZero();
        return false;
      }

      Eigen::Matrix3d assembly_from_module = Eigen::Matrix3d::Identity();
      if (module_id != leader_id) {
        try {
          const geometry_msgs::TransformStamped transform =
              beetle_navigator_->getTfBuffer().lookupTransform(
                  leader_cog_frame, module_cog_frame, ros::Time(0));
          tf::Quaternion quaternion;
          tf::quaternionMsgToTF(transform.transform.rotation, quaternion);
          tf::matrixTFToEigen(tf::Matrix3x3(quaternion), assembly_from_module);
        } catch (tf2::TransformException& ex) {
          status = "unavailable:tf_module_" + std::to_string(module_id);
          ROS_WARN_THROTTLE(
              1.0, "[FormationSpatialSum] %s -> %s failed: %s",
              module_cog_frame.c_str(), leader_cog_frame.c_str(), ex.what());
          formation_wrench.setZero();
          return false;
        }
      }

      Eigen::Vector3d module_offset_body;
      if (!unified_controller_->getModuleBodyOffsetFromLeader(
              module_id, module_offset_body)) {
        status = "unavailable:geometry_module_" + std::to_string(module_id);
        formation_wrench.setZero();
        return false;
      }

      const Eigen::Vector3d force_assembly =
          assembly_from_module * wrench_it->second.head(3);
      const Eigen::Vector3d torque_module_assembly =
          assembly_from_module * wrench_it->second.tail(3);
      const Eigen::Vector3d assembly_cog_to_module_cog =
          cog_from_body * (module_offset_body - formation_cog_body);
      formation_wrench.head(3) += force_assembly;
      formation_wrench.tail(3) += torque_module_assembly +
          assembly_cog_to_module_cog.cross(force_assembly);
    }

    status = "ready";
    return formation_wrench.allFinite();
  }

  void BeetleController::publishSpatialWrench(
      ros::Publisher& publisher, const Eigen::VectorXd& wrench) const
  {
    if (wrench.size() != 6 || !wrench.allFinite()) return;
    geometry_msgs::WrenchStamped msg;
    msg.header.stamp = ros::Time::now();
    msg.header.frame_id = "assembly_cog";
    msg.wrench.force.x = wrench(0);
    msg.wrench.force.y = wrench(1);
    msg.wrench.force.z = wrench(2);
    msg.wrench.torque.x = wrench(3);
    msg.wrench.torque.y = wrench(4);
    msg.wrench.torque.z = wrench(5);
    publisher.publish(msg);
  }

  void BeetleController::publishSpatialSumStatus(
      ros::Publisher& publisher, std::string& previous_status,
      const std::string& key, const std::string& status)
  {
    if (status == previous_status) return;
    previous_status = status;
    diagnostic_msgs::KeyValue msg;
    msg.key = key;
    msg.value = status;
    publisher.publish(msg);
  }

  void BeetleController::estWrenchTaskCallback(const beetle::TaggedWrench & msg)
  {
    int id = msg.index;
    geometry_msgs::Wrench wrench_msg = msg.wrench.wrench;
    double time_stamp = msg.wrench.header.stamp.toSec();
    Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
    wrench(0) =  wrench_msg.force.x;
    wrench(1) =  wrench_msg.force.y;
    wrench(2) =  wrench_msg.force.z;
    wrench(3) =  wrench_msg.torque.x;
    wrench(4) =  wrench_msg.torque.y;
    wrench(5) =  wrench_msg.torque.z;
    std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
    est_wrench_task_list_[id] = wrench;
  }

  void BeetleController::singleDesiredExternalWrenchCallback(
    const geometry_msgs::WrenchStamped & msg)
  {
    const std::string & frame_id = msg.header.frame_id;
    const bool body_frame =
        frame_id == "fc" || frame_id == "body" ||
        frame_id == "base_link" || frame_id == "cog";

    Eigen::VectorXd desired = Eigen::VectorXd::Zero(6);
    desired(0) = msg.wrench.force.x;
    desired(1) = msg.wrench.force.y;
    desired(2) = msg.wrench.force.z;
    desired(3) = msg.wrench.torque.x;
    desired(4) = msg.wrench.torque.y;
    desired(5) = msg.wrench.torque.z;

    std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
    if(!body_frame || !desired.allFinite()){
      single_desired_wrench_.setZero();
      single_desired_wrench_timestamp_ = -1.0;
      ROS_WARN_THROTTLE(
          1.0,
          "[BeetleController] rejecting single-UAV wrench: "
          "expected finite CoG body-frame data, frame_id='%s'",
          frame_id.c_str());
      return;
    }
    single_desired_wrench_ = desired;
    // Receipt time avoids cross-machine clock skew; the control path also
    // rejects negative age after a simulation clock reset.
    single_desired_wrench_timestamp_ = ros::Time::now().toSec();
  }

  void BeetleController::desiredExternalWrenchCallback(const geometry_msgs::WrenchStamped & msg)
  {
    // Legacy topic alias for formation-level desired wrench.
    //
    // Storage semantic:
    //   formation_desired_wrench_ = FULL formation-level wrench on EVERY module.
    //   Unified mode consumes it only in computeUnifiedAllocation(); it is not
    //   injected as PID persistent FF.
    //
    // Legacy LF per-module command shares (est_wrench_task_list_) are published
    // by BeetleInterface on /<robot>{i}/est_wrench_task and arrive through
    // estWrenchTaskCallback. Unified mode does not consume them.

    Eigen::VectorXd desired = Eigen::VectorXd::Zero(6);
    desired(0) = msg.wrench.force.x;
    desired(1) = msg.wrench.force.y;
    desired(2) = msg.wrench.force.z;
    desired(3) = msg.wrench.torque.x;
    desired(4) = msg.wrench.torque.y;
    desired(5) = msg.wrench.torque.z;

    // Every module stores the FULL desired wrench (semantic unified across modules).
    {
      std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
      formation_desired_wrench_ = desired;
      // Freshness is measured at receipt time to tolerate cross-machine clock skew.
      formation_desired_wrench_timestamp_ = ros::Time::now().toSec();
    }

    // Only LEADER rebroadcasts to followers so every module sees the same value.
    if(beetle_navigator_->getModuleState() != LEADER) {
      return;
    }

    std::map<int, bool> assembly_flag = beetle_navigator_->getAssemblyFlags();
    int leader_id = beetle_navigator_->getLeaderID();
    ros::Time stamp = msg.header.stamp;

    // Rebroadcast FULL desired wrench to all followers so every module stores
    // the same formation_desired_wrench_ (FULL semantic).
    for(const auto & item : assembly_flag) {
      if(!item.second) continue;
      if(item.first == leader_id) continue;  // skip LEADER to avoid cascade
      if(desired_ext_wrench_pubs_.count(item.first) == 0) continue;
      geometry_msgs::WrenchStamped fw;
      fw.header.stamp = stamp;
      fw.wrench.force.x = desired(0);
      fw.wrench.force.y = desired(1);
      fw.wrench.force.z = desired(2);
      fw.wrench.torque.x = desired(3);
      fw.wrench.torque.y = desired(4);
      fw.wrench.torque.z = desired(5);
      desired_ext_wrench_pubs_[item.first].publish(fw);
    }
  }

  void BeetleController::desiredExternalWrenchWeightsCallback(const std_msgs::Float32MultiArray & msg)
  {
    if (msg.data.size() < 6) {
      ROS_WARN_THROTTLE(1.0,
                        "[BeetleController] desired_external_wrench_weights expects 6 values, got %zu",
                        msg.data.size());
      return;
    }

    Eigen::VectorXd weights = Eigen::VectorXd::Zero(6);
    for (int i = 0; i < 6; i++) {
      weights(i) = std::max(0.0, static_cast<double>(msg.data[i]));
    }

    {
      std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
      formation_desired_wrench_weights_ = weights;
      formation_desired_wrench_weights_timestamp_ = ros::Time::now().toSec();
    }

    if (beetle_navigator_->getModuleState() != LEADER) {
      return;
    }

    std::map<int, bool> assembly_flag = beetle_navigator_->getAssemblyFlags();
    int leader_id = beetle_navigator_->getLeaderID();
    for (const auto & item : assembly_flag) {
      if (!item.second) continue;
      if (item.first == leader_id) continue;
      if (desired_ext_wrench_weights_pubs_.count(item.first) == 0) continue;
      desired_ext_wrench_weights_pubs_[item.first].publish(msg);
    }
  }

  bool BeetleController::setUnifiedModeCb(std_srvs::SetBool::Request &req,
                                          std_srvs::SetBool::Response &res)
  {
    unified_control_mode_ = req.data;
    if (req.data) {
      publishModuleModel();
    }
    // Write to rosparam for consistency (backward compat with rosparam-based tools)
    ros::NodeHandle control_nh(nh_, "controller");
    control_nh.setParam("unified_control_mode", req.data);
    res.success = true;
    res.message = req.data ? "unified mode enabled" : "unified mode disabled";
    ROS_INFO("[BeetleController] set_unified_mode service: %s", res.message.c_str());
    return true;
  }

  void BeetleController::formationDesiredWrenchCallback(const geometry_msgs::WrenchStamped& msg)
  {
    // Receive desired formation-level wrench (formation body frame, full 6D).
    // Reuse the legacy callback so leader rebroadcast and storage semantics
    // stay identical across both input topics.
    desiredExternalWrenchCallback(msg);
  }

  void BeetleController::formationDesiredWrenchWeightsCallback(const std_msgs::Float32MultiArray& msg)
  {
    desiredExternalWrenchWeightsCallback(msg);
  }

  bool BeetleController::computeFormationRpError(
      const tf::Vector3& target_rpy,
      tf::Vector3& formation_rpy,
      tf::Vector3& formation_rp_error,
      Eigen::Vector2d& rp_weight_sum)
  {
    formation_rpy = rpy_;
    formation_rp_error.setValue(target_rpy.x() - rpy_.x(),
                                target_rpy.y() - rpy_.y(),
                                0.0);
    rp_weight_sum.setZero();

    const std::vector<int> assembled_ids = beetle_navigator_->getAssemblyIds();
 
    if (assembled_ids.empty() || !unified_controller_) return false;

    const std::string robot_name = beetle_navigator_->getMyName();
    const Eigen::Vector3d formation_cog_offset =
        unified_controller_->getFormationCogOffset();
    // const Eigen::Matrix3d cog_from_body =
    //    robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();
    const Eigen::Matrix3d D =
    robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();

    double roll_err_sum = 0.0;
    double pitch_err_sum = 0.0;
    double roll_sum = 0.0;
    double pitch_sum = 0.0;

    for (int module_id : assembled_ids) {
      double module_mass = 0.0;
      Eigen::Matrix3d module_inertia = Eigen::Matrix3d::Zero();
      if (!unified_controller_->getModuleMassInertia(
              module_id, module_mass, module_inertia)) {
        return false;
      }
 
      const std::string module_root_frame =
          robot_name + std::to_string(module_id) + "/root";

      geometry_msgs::TransformStamped world_tf;
      try {
        world_tf = beetle_navigator_->getTfBuffer().lookupTransform(
            "world", module_root_frame, ros::Time(0));
      } catch (tf2::TransformException& ex) {
        ROS_WARN_THROTTLE(
            1.0,
            "[UnifiedCtrl RP-I] formation attitude TF failed id=%d (%s); using local RP error",
            module_id, ex.what());
        return false;
      }

      // Eigen::Vector3d module_offset;
      // if (!unified_controller_->getModuleBodyOffsetFromLeader(
      //         module_id, module_offset)) {
      //   return false;
      // }
      // Eigen::Vector3d d = module_offset - formation_cog_offset;
      // + Eigen::Matrix3d R_Li;
      // if (!unified_controller_->getModuleRotationFromLeader(module_id, R_Li)) {
      // 	return false;
      // }
      // // Eigen::Matrix3d inertia_about_form =
      // //     module_inertia +
      // //     module_mass * (d.dot(d) * Eigen::Matrix3d::Identity() -
      // //                    d * d.transpose());
      // // inertia_about_form =
      // //     cog_from_body * inertia_about_form * cog_from_body.transpose();

      // const double roll_weight = inertia_about_form(0, 0);
      // const double pitch_weight = inertia_about_form(1, 1);
      Eigen::Vector3d module_offset;
      Eigen::Matrix3d R_Li;

      if (!unified_controller_->getModuleBodyOffsetFromLeader(
							      module_id, module_offset) ||
	  !unified_controller_->getModuleRotationFromLeader(
							    module_id, R_Li)) {
	return false;
      }
      
      const Eigen::Vector3d d =
	module_offset - formation_cog_offset;

      const Eigen::Matrix3d inertia_leader =
	R_Li * module_inertia * R_Li.transpose();

      const Eigen::Matrix3d inertia_about_formation =
	inertia_leader +
	module_mass * (
		       d.squaredNorm() * Eigen::Matrix3d::Identity()
		       - d * d.transpose());

      const Eigen::Matrix3d inertia_cog =
	D * inertia_about_formation * D.transpose();

      const double roll_weight = inertia_cog(0, 0);
      const double pitch_weight = inertia_cog(1, 1);

      if (!std::isfinite(roll_weight) ||
	  !std::isfinite(pitch_weight) ||
	  roll_weight <= 1e-9 ||
	  pitch_weight <= 1e-9) {
	return false;
      }
      if (!std::isfinite(roll_weight) || !std::isfinite(pitch_weight) ||
          roll_weight <= 1e-9 || pitch_weight <= 1e-9) {
        return false;
      }

      // tf::Quaternion module_quat;
      // tf::quaternionMsgToTF(world_tf.transform.rotation, module_quat);
      // double module_roll, module_pitch, module_yaw;
      // tf::Matrix3x3(module_quat).getRPY(module_roll, module_pitch, module_yaw);
      const auto& q_msg = world_tf.transform.rotation;
      Eigen::Quaterniond q_W_Ci(
				q_msg.w, q_msg.x, q_msg.y, q_msg.z);
      if (!q_W_Ci.coeffs().allFinite() ||
	  q_W_Ci.norm() < 1e-8) {
	return false;
      }

      q_W_Ci.normalize();
      const Eigen::Matrix3d R_W_CL =
	q_W_Ci.toRotationMatrix()
	 * R_Li.transpose() * D.transpose();

      Eigen::Quaterniond q_W_CL(R_W_CL);
      q_W_CL.normalize();

      const tf::Quaternion q_tf(
				q_W_CL.x(), q_W_CL.y(),
				q_W_CL.z(), q_W_CL.w());

      double module_roll, module_pitch, module_yaw;

      tf::Matrix3x3(q_tf).getRPY(
				 module_roll, module_pitch, module_yaw);
      const double roll_err =
	angles::shortest_angular_distance(module_roll, target_rpy.x());
      //const double pitch_err = target_rpy.y() - module_pitch;
      const double pitch_err =
	angles::shortest_angular_distance(module_pitch, target_rpy.y());
      
      roll_err_sum += roll_weight * roll_err;
      pitch_err_sum += pitch_weight * pitch_err;
      roll_sum += roll_weight * module_roll;
      pitch_sum += pitch_weight * module_pitch;
      rp_weight_sum.x() += roll_weight;
      rp_weight_sum.y() += pitch_weight;
    }

    if (rp_weight_sum.x() <= 1e-9 || rp_weight_sum.y() <= 1e-9) {
      return false;
    }

    formation_rp_error.setValue(roll_err_sum / rp_weight_sum.x(),
                                pitch_err_sum / rp_weight_sum.y(),
                                0.0);
    formation_rpy.setValue(roll_sum / rp_weight_sum.x(),
                           pitch_sum / rp_weight_sum.y(),
                           rpy_.z());
    return true;
  }

  void BeetleController::logFollowerAllocationImbalance(
      const Eigen::VectorXd& target_wrench_acc,
      double alloc_ms,
      double since_pub,
      bool alloc_ok)
  {
    if (!alloc_ok ||
        beetle_navigator_->getModuleState() != FOLLOWER ||
        navigator_->getNaviState() != aerial_robot_navigation::HOVER_STATE) {
      return;
    }

    const std::vector<int> assembled_ids = beetle_navigator_->getAssemblyIds();
    std::vector<int> active_ids;

    for (int id : assembled_ids) {
      BeetleUnifiedController::ModuleModelDescriptor model;
      if (!unified_controller_->getModuleModelDescriptor(id, model)) {
        return;
      }

      if (!model.is_passive) {
        active_ids.push_back(id);
      }
    }

    const std::map<int, BeetleUnifiedController::ModuleCommand> module_commands =
        unified_controller_->getModuleCommands();
    const int module_num = static_cast<int>(active_ids.size());
    if (module_num <= 1 || module_commands.empty()) return;

    int local_index = -1;
    std::vector<double> module_means(module_num, 0.0);
    std::vector<double> module_min(module_num, 0.0);
    std::vector<double> module_max(module_num, 0.0);
    double sum_means = 0.0;
    double min_mean = 0.0;
    double max_mean = 0.0;
    for (int m = 0; m < module_num; m++) {
      if (active_ids[m] == beetle_navigator_->getMyID()) local_index = m;

      const auto cmd_it = module_commands.find(active_ids[m]);
      if (cmd_it == module_commands.end() || cmd_it->second.full_thrusts.empty()) return;

      double thrust_sum = 0.0;
      double local_min = 0.0;
      double local_max = 0.0;
      const std::vector<float>& full_thrusts = cmd_it->second.full_thrusts;
      for (size_t r = 0; r < full_thrusts.size(); r++) {
        const double thrust = full_thrusts[r];
        thrust_sum += thrust;
        if (r == 0) {
          local_min = thrust;
          local_max = thrust;
        } else {
          local_min = std::min(local_min, thrust);
          local_max = std::max(local_max, thrust);
        }
      }

      module_means[m] = thrust_sum / full_thrusts.size();
      module_min[m] = local_min;
      module_max[m] = local_max;
      sum_means += module_means[m];
      if (m == 0) {
        min_mean = module_means[m];
        max_mean = module_means[m];
      } else {
        min_mean = std::min(min_mean, module_means[m]);
        max_mean = std::max(max_mean, module_means[m]);
      }
    }
    if (local_index < 0) return;

    const double local_mean = module_means[local_index];
    const double other_mean = (module_num > 1) ? (sum_means - local_mean) / (module_num - 1) : local_mean;
    const double local_minus_other = local_mean - other_mean;
    const double spread = max_mean - min_mean;
    const double pitch_i = pid_controllers_.at(PITCH).getITerm();
    const double applied_pitch_i =
        (target_wrench_acc.size() >= 6) ? target_wrench_acc(4) : pitch_i;
    const double pitch_err = target_rpy_.y() - rpy_.y();
    const double pitch_err_i = pid_controllers_.at(PITCH).getErrI();
    Eigen::VectorXd unified_reference_wrench_acc_snapshot;
    ros::Time unified_cmd_stamp_snapshot;
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_reference_wrench_acc_snapshot = unified_reference_wrench_acc_;
      unified_cmd_stamp_snapshot = unified_cmd_stamp_;
    }
    const double leader_pitch_i =
        (unified_reference_wrench_acc_snapshot.size() >= 6) ? unified_reference_wrench_acc_snapshot(4) : 0.0;
    const double ref_age =
        unified_cmd_stamp_snapshot.isZero() ? -1.0 : (ros::Time::now() - unified_cmd_stamp_snapshot).toSec();

    const bool suspicious =
        std::abs(local_minus_other) > 2.0 ||
        spread > 4.0 ||
        std::abs(applied_pitch_i) > 3.0 ||
        std::abs(applied_pitch_i - leader_pitch_i) > 3.0;
    if (!suspicious) return;

    std::ostringstream means_ss;
    means_ss << std::fixed << std::setprecision(2);
    for (int m = 0; m < module_num; m++) {
      if (m > 0) means_ss << ",";
      means_ss << active_ids[m] << ":" << module_means[m];
    }
    const std::string module_means_str = means_ss.str();

    ROS_WARN_THROTTLE(
        2.0,
        "[UnifiedCtrl FollowerImbalance] id=%d thrust_mean(local/other/diff/spread)=%.2f/%.2f/%+.2f/%.2f "
        "local_minmax=%.2f/%.2f module_means=[%s] "
        "pitch(err/err_i/p/local_i/applied_i/d)=%.4f/%.4f/%.3f/%.3f/%.3f/%.3f "
        "pitch_target/current=%.4f/%.4f leader_pitch_i=%.3f ref_age=%.3f "
        "wrench_z_pitch=%.3f/%.3f alloc_ms=%.2f since_pub=%.3f",
        beetle_navigator_->getMyID(),
        local_mean, other_mean, local_minus_other, spread,
        module_min[local_index], module_max[local_index],
        module_means_str.c_str(),
        pitch_err, pitch_err_i,
        pid_controllers_.at(PITCH).getPTerm(), pitch_i, applied_pitch_i,
        pid_controllers_.at(PITCH).getDTerm(),
        target_rpy_.y(), rpy_.y(), leader_pitch_i, ref_age,
        target_wrench_acc(2), target_wrench_acc(4),
        alloc_ms, since_pub);
  }

  void BeetleController::publishAssembleDebug(
      const tf::Vector3& formation_pos, const tf::Vector3& formation_vel,
      const tf::Vector3& formation_rpy,
      const tf::Vector3& formation_rp_error,
      const tf::Vector3& target_formation_pos, bool alloc_ok,
      const Eigen::VectorXd& target_wrench_acc,
      const Eigen::VectorXd& formation_wrench_cmd,
      double yaw_pid_raw)
  {
    // 1. PID debug: formation-level pose control PID
    assemble_pid_msg_.header.stamp = ros::Time::now();

    // X
    assemble_pid_msg_.x.total.at(0) = pid_controllers_.at(X).result();
    assemble_pid_msg_.x.p_term.at(0) = pid_controllers_.at(X).getPTerm();
    assemble_pid_msg_.x.i_term.at(0) = pid_controllers_.at(X).getITerm();
    assemble_pid_msg_.x.d_term.at(0) = pid_controllers_.at(X).getDTerm();
    assemble_pid_msg_.x.target_p = target_formation_pos.x();
    assemble_pid_msg_.x.err_p = target_formation_pos.x() - formation_pos.x();
    assemble_pid_msg_.x.target_d = target_vel_.x();
    assemble_pid_msg_.x.err_d = target_vel_.x() - formation_vel.x();

    // Y
    assemble_pid_msg_.y.total.at(0) = pid_controllers_.at(Y).result();
    assemble_pid_msg_.y.p_term.at(0) = pid_controllers_.at(Y).getPTerm();
    assemble_pid_msg_.y.i_term.at(0) = pid_controllers_.at(Y).getITerm();
    assemble_pid_msg_.y.d_term.at(0) = pid_controllers_.at(Y).getDTerm();
    assemble_pid_msg_.y.target_p = target_formation_pos.y();
    assemble_pid_msg_.y.err_p = target_formation_pos.y() - formation_pos.y();
    assemble_pid_msg_.y.target_d = target_vel_.y();
    assemble_pid_msg_.y.err_d = target_vel_.y() - formation_vel.y();

    // Z
    assemble_pid_msg_.z.total.at(0) = pid_controllers_.at(Z).result();
    assemble_pid_msg_.z.p_term.at(0) = pid_controllers_.at(Z).getPTerm();
    assemble_pid_msg_.z.i_term.at(0) = pid_controllers_.at(Z).getITerm();
    assemble_pid_msg_.z.d_term.at(0) = pid_controllers_.at(Z).getDTerm();
    assemble_pid_msg_.z.target_p = target_formation_pos.z();
    assemble_pid_msg_.z.err_p = target_formation_pos.z() - formation_pos.z();
    assemble_pid_msg_.z.target_d = target_vel_.z();
    assemble_pid_msg_.z.err_d = target_vel_.z() - formation_vel.z();

    // Roll
    assemble_pid_msg_.roll.total.at(0) = pid_controllers_.at(ROLL).result();
    assemble_pid_msg_.roll.p_term.at(0) = pid_controllers_.at(ROLL).getPTerm();
    assemble_pid_msg_.roll.i_term.at(0) = pid_controllers_.at(ROLL).getITerm();
    assemble_pid_msg_.roll.d_term.at(0) = pid_controllers_.at(ROLL).getDTerm();
    assemble_pid_msg_.roll.target_p = target_rpy_.x();
    assemble_pid_msg_.roll.err_p = formation_rp_error.x();
    assemble_pid_msg_.roll.target_d = target_omega_.x();
    assemble_pid_msg_.roll.err_d = target_omega_.x() - omega_.x();

    // Pitch
    assemble_pid_msg_.pitch.total.at(0) = pid_controllers_.at(PITCH).result();
    assemble_pid_msg_.pitch.p_term.at(0) = pid_controllers_.at(PITCH).getPTerm();
    assemble_pid_msg_.pitch.i_term.at(0) = pid_controllers_.at(PITCH).getITerm();
    assemble_pid_msg_.pitch.d_term.at(0) = pid_controllers_.at(PITCH).getDTerm();
    assemble_pid_msg_.pitch.target_p = target_rpy_.y();
    assemble_pid_msg_.pitch.err_p = formation_rp_error.y();
    assemble_pid_msg_.pitch.target_d = target_omega_.y();
    assemble_pid_msg_.pitch.err_d = target_omega_.y() - omega_.y();

    // Yaw
    assemble_pid_msg_.yaw.total.at(0) = pid_controllers_.at(YAW).result();
    assemble_pid_msg_.yaw.p_term.at(0) = pid_controllers_.at(YAW).getPTerm();
    assemble_pid_msg_.yaw.i_term.at(0) = pid_controllers_.at(YAW).getITerm();
    assemble_pid_msg_.yaw.d_term.at(0) = pid_controllers_.at(YAW).getDTerm();
    assemble_pid_msg_.yaw.target_p = target_rpy_.z();
    assemble_pid_msg_.yaw.err_p = angles::shortest_angular_distance(rpy_.z(), target_rpy_.z());
    assemble_pid_msg_.yaw.target_d = target_omega_.z();
    assemble_pid_msg_.yaw.err_d = target_omega_.z() - omega_.z();

    assemble_pid_pub_.publish(assemble_pid_msg_);

    // 2. Vectoring force
    if (alloc_ok) {
      const Eigen::VectorXd vf = unified_controller_->getTargetVectoringForce();
      std_msgs::Float32MultiArray vf_msg;
      vf_msg.data.resize(vf.size());
      for (int i = 0; i < vf.size(); i++)
        vf_msg.data[i] = static_cast<float>(vf(i));
      assemble_vectoring_f_pub_.publish(vf_msg);

      // 3. Formation allocated wrench (PC allocation model, not actuator telemetry)
      Eigen::VectorXd rw = unified_controller_->getAllocatedWrenchCog();
      geometry_msgs::WrenchStamped wrench_msg;
      wrench_msg.header.stamp = ros::Time::now();
      wrench_msg.header.frame_id = "assembly_cog";
      wrench_msg.wrench.force.x = rw(0);
      wrench_msg.wrench.force.y = rw(1);
      wrench_msg.wrench.force.z = rw(2);
      wrench_msg.wrench.torque.x = rw(3);
      wrench_msg.wrench.torque.y = rw(4);
      wrench_msg.wrench.torque.z = rw(5);
      assemble_formation_wrench_pub_.publish(wrench_msg);

      if (unified_towing_debug_log_ && formation_wrench_cmd.size() >= 6) {
        const double ff_norm = formation_wrench_cmd.head(3).norm() +
                               formation_wrench_cmd.tail(3).norm();
        if (ff_norm > 1e-3) {
          auto fmtWrench = [](const Eigen::VectorXd& v) {
            std::ostringstream os;
            os << std::fixed << std::setprecision(3);
            if (v.size() < 6) {
              os << "[invalid:" << v.size() << "]";
            } else {
              os << "[" << v(0) << "," << v(1) << "," << v(2)
                 << ";" << v(3) << "," << v(4) << "," << v(5) << "]";
            }
            return os.str();
          };
          Eigen::VectorXd allocated = unified_controller_->getAllocatedWrenchCog();
          std::ostringstream ss;
          ss << std::fixed << std::setprecision(3)
             << "[UnifiedTowingDiag] ff=" << fmtWrench(formation_wrench_cmd)
             << " allocated=" << fmtWrench(allocated)
             << " wrench_acc=" << fmtWrench(target_wrench_acc)
             << " pid_acc_w=["
             << pid_controllers_.at(X).result() << ","
             << pid_controllers_.at(Y).result() << ","
             << pid_controllers_.at(Z).result() << "]"
             << " pos_err=["
             << target_formation_pos.x() - formation_pos.x() << ","
             << target_formation_pos.y() - formation_pos.y() << ","
             << target_formation_pos.z() - formation_pos.z() << "]"
             << " vel_err=["
             << target_vel_.x() - formation_vel.x() << ","
             << target_vel_.y() - formation_vel.y() << ","
             << target_vel_.z() - formation_vel.z() << "]"
             << " rpy=[cur="
             << formation_rpy.x() << "," << formation_rpy.y() << "," << rpy_.z()
             << ",target="
             << target_rpy_.x() << "," << target_rpy_.y() << "," << target_rpy_.z()
             << ",err="
             << formation_rp_error.x() << ","
             << formation_rp_error.y() << ","
             << angles::shortest_angular_distance(rpy_.z(), target_rpy_.z()) << "]"
             << " yaw_raw=" << yaw_pid_raw;
          ROS_INFO_STREAM_THROTTLE(unified_towing_debug_log_period_, ss.str());
        }
      }
    }
  }

  // =====================================================================
  // runUnifiedControlCommon: symmetric unified-mode control body.
  // Executed on BOTH leader and follower. Each module uses its own
  // estimator / navigator / TF state. The leader additionally broadcasts
  // a debug reference and feeds the formation-level momentum observer.
  // =====================================================================
  void BeetleController::runUnifiedControlCommon(bool is_leader)
  {
    int my_id = beetle_navigator_->getMyID();
    int leader_id = beetle_navigator_->getLeaderID();
    bool unified_cmd_received_snapshot = false;
    ros::Time unified_cmd_stamp_snapshot;
    Eigen::VectorXd unified_reference_wrench_acc_snapshot = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd unified_reference_desired_wrench_snapshot = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd unified_reference_desired_wrench_weights_snapshot = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd unified_reference_observer_feedback_wrench_snapshot = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd unified_reference_observer_feedback_wrench_weights_snapshot = Eigen::VectorXd::Zero(6);
    tf::Vector3 leader_target_pos_snapshot;
    tf::Vector3 leader_target_vel_snapshot;
    tf::Vector3 leader_target_acc_snapshot;
    tf::Vector3 leader_target_rpy_snapshot;
    tf::Vector3 leader_final_target_baselink_rpy_snapshot;
    tf::Vector3 leader_target_omega_snapshot;
    tf::Vector3 leader_target_ang_acc_snapshot;
    {
      std::lock_guard<std::mutex> lock(unified_reference_mutex_);
      unified_cmd_received_snapshot = unified_cmd_received_;
      unified_cmd_stamp_snapshot = unified_cmd_stamp_;
      unified_reference_wrench_acc_snapshot = unified_reference_wrench_acc_;
      unified_reference_desired_wrench_snapshot = unified_reference_desired_wrench_;
      unified_reference_desired_wrench_weights_snapshot =
          unified_reference_desired_wrench_weights_;
      unified_reference_observer_feedback_wrench_snapshot =
          unified_reference_observer_feedback_wrench_;
      unified_reference_observer_feedback_wrench_weights_snapshot =
          unified_reference_observer_feedback_wrench_weights_;
      leader_target_pos_snapshot = leader_target_pos_;
      leader_target_vel_snapshot = leader_target_vel_;
      leader_target_acc_snapshot = leader_target_acc_;
      leader_target_rpy_snapshot = leader_target_rpy_;
      leader_final_target_baselink_rpy_snapshot = leader_final_target_baselink_rpy_;
      leader_target_omega_snapshot = leader_target_omega_;
      leader_target_ang_acc_snapshot = leader_target_ang_acc_;
    }
    const double reference_snapshot_now = ros::Time::now().toSec();
    const bool unified_reference_snapshot_fresh =
        unified_cmd_received_snapshot &&
        !unified_cmd_stamp_snapshot.isZero() &&
        (unified_reference_timeout_ <= 0.0 ||
         reference_snapshot_now - unified_cmd_stamp_snapshot.toSec() <= unified_reference_timeout_);
    // --- Gather local state ---
    markUnifiedDebugStage("run_common_state_enter");
    pos_ = estimator_->getPos(Frame::COG, estimate_mode_);
    vel_ = estimator_->getVel(Frame::COG, estimate_mode_);
    const auto target_snapshot = navigator_->getTargetSnapshot();
    target_pos_ = target_snapshot.pos;
    target_vel_ = target_snapshot.vel;
    target_acc_ = target_snapshot.acc;

    tf::Quaternion cog2baselink_rot;
    tf::quaternionKDLToTF(robot_model_->getCogDesireOrientation<KDL::Rotation>(), cog2baselink_rot);
    const tf::Matrix3x3 baselink_rot =
        estimator_->getOrientation(Frame::BASELINK, estimate_mode_);
    tf::Matrix3x3 cog_rot =
        baselink_rot * tf::Matrix3x3(cog2baselink_rot).inverse();
    double r, p, y_angle; cog_rot.getRPY(r, p, y_angle);
    rpy_.setValue(r, p, y_angle);
    omega_ = estimator_->getAngularVel(Frame::COG, estimate_mode_);

    // [Fix A] Restore the canonical cog-frame tracker pattern: rely solely on
    // navigator_->getTargetRPY(), which is the spinal-side rate-limited target.
    // Previously this routine overwrote x/y with beetle_navigator_->getFinalTargetBaselinkRPY(),
    // i.e. the *unramped* final baselink target. That mismatch injected a step (up to
    // ~0.2 rad on pitch=0.2 hover transitions) directly into the outer PID error,
    // causing pitch_i wind-up and a cascading Z drop. Removing the override restores
    // the same single-source-of-truth used by PoseLinearController (see
    // pose_linear_controller.cpp:244).
    target_rpy_ = target_snapshot.rpy;
    tf::Matrix3x3 target_rot; target_rot.setRPY(target_rpy_.x(), target_rpy_.y(), target_rpy_.z());
    tf::Vector3 target_baselink_rpy = beetle_navigator_->getFinalTargetBaselinkRPY();
    target_baselink_rpy.setZ(target_rpy_.z());
    tf::Matrix3x3 target_baselink_rot;
    target_baselink_rot.setRPY(target_baselink_rpy.x(),
                               target_baselink_rpy.y(),
                               target_baselink_rpy.z());
    tf::Vector3 target_omega = target_snapshot.omega;
    target_omega_ = cog_rot.inverse() * target_rot * target_omega;
    target_ang_acc_ = target_snapshot.ang_acc;
    markUnifiedDebugStage("run_common_state_ready");

    // --- Formation geometry: each module computes locally ---
    markUnifiedDebugStage("formation_geometry_enter");
    const double payload_old_mass = unified_controller_->getFormationMass();
    const Eigen::Vector3d payload_old_cog = unified_controller_->getFormationCogOffset();
    const Eigen::Matrix3d payload_old_inertia = unified_controller_->getFormationInertia();
    bool payload_model_step = false;
    if (unified_controller_->onlinePayloadEnabled()) {
      double body_roll, body_pitch, body_yaw;
      baselink_rot.getRPY(body_roll, body_pitch, body_yaw);
      bool task_active = false;
      {
        std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
        const double age = ros::Time::now().toSec() - formation_desired_wrench_timestamp_;
        task_active = formation_desired_wrench_timestamp_ > 0.0 &&
            (desired_wrench_timeout_ <= 0.0 || age <= desired_wrench_timeout_) &&
            formation_desired_wrench_.norm() > 1e-3;
      }
      if (!is_leader && unified_reference_snapshot_fresh &&
          unified_reference_desired_wrench_snapshot.norm() > 1e-3) task_active = true;
      const bool in_hover = navigator_->getNaviState() == aerial_robot_navigation::HOVER_STATE &&
                            !navigator_->getForceLandingFlag();
      const double cmd_age = ros::Time::now().toSec() - last_unified_command_pub_time_;
      const bool ready = !unified_external_wrench_feedback_ && !task_active &&
          (is_leader || unified_reference_snapshot_fresh) &&
          last_unified_command_pub_time_ >= 0.0 && cmd_age >= 0.0 && cmd_age < 0.10 &&
          vel_.length() < 0.12 && omega_.length() < 0.15 &&
          target_vel_.length() < 0.05 && target_omega_.length() < 0.05 &&
          std::abs(body_roll) < 0.0873 && std::abs(body_pitch) < 0.0873 &&
          std::abs(target_baselink_rpy.x()) < 0.05 && std::abs(target_baselink_rpy.y()) < 0.05;
      payload_model_step = unified_controller_->advanceOnlinePayloadModel(
          ready && unified_controller_->spinalObserverInputReady(), in_hover);
    }
    bool geometry_ok = unified_controller_->updateFormationGeometry();
    if (!geometry_ok && payload_model_step) {
      unified_controller_->rollbackOnlinePayloadStep();
      geometry_ok = unified_controller_->updateFormationGeometry();
      payload_model_step = false;
    }
    if (!geometry_ok) {
      ROS_ERROR_THROTTLE(1.0, "[UnifiedCtrl] Formation geometry update failed");
    }
    // Bumpless transfer for the nominal acceleration-space PID target. The
    // QP, spinal PD and saturation can still change actual rotor forces.
    if (geometry_ok && payload_model_step && payload_old_mass > 0.0) {
      const double new_mass = unified_controller_->getFormationMass();
      const double ratio = payload_old_mass / new_mass;
      const tf::Vector3 a_old_world(pid_controllers_.at(X).result(),
                                   pid_controllers_.at(Y).result(),
                                   pid_controllers_.at(Z).result());
      auto set_i_output = [&](int axis, double output) {
        auto& pid = pid_controllers_.at(axis);
        const double ki = pid.getIGain();
        if (ki > 1e-9 && std::isfinite(output)) {
          const double limit = pid.getLimitI();
          pid.setErrI(boost::algorithm::clamp(output, -limit, limit) / ki);
        }
      };
      for (const int axis : {X, Y, Z}) {
        auto& pid = pid_controllers_.at(axis);
        set_i_output(axis, pid.getITerm() + (ratio - 1.0) * pid.result());
      }
      if (is_leader) {
        const Eigen::Matrix3d D = robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();
        const Eigen::Matrix3d I_old = D * payload_old_inertia * D.transpose();
        const Eigen::Matrix3d I_new = D * unified_controller_->getFormationInertia() * D.transpose();
        const Eigen::Vector3d dr = D * (unified_controller_->getFormationCogOffset() - payload_old_cog);
        const tf::Vector3 f_old_tf = cog_rot.inverse() * a_old_world * payload_old_mass;
        const Eigen::Vector3d f_old(f_old_tf.x(), f_old_tf.y(), f_old_tf.z());
        const Eigen::Vector3d alpha_old(pid_controllers_.at(ROLL).getITerm(),
                                        pid_controllers_.at(PITCH).getITerm(), 0.0);
        const Eigen::Vector3d tau_new = I_old * alpha_old - dr.cross(f_old);
        const Eigen::Vector3d alpha_new = I_new.ldlt().solve(tau_new);
        set_i_output(ROLL, alpha_new.x());
        set_i_output(PITCH, alpha_new.y());
      }
      ROS_INFO("[OnlinePayload] model mass %.4f -> %.4f kg", payload_old_mass, new_mass);
    }
    markUnifiedDebugStage("formation_geometry_ready");
    // Detect geometry changes (e.g., peer ModuleModel late-arrival flipping the
    // formation from leader-only fallback to true heterogeneous mass-weighted).
    // The leader's cascade_alloc_sent_ is re-armed internally by
    // updateFormationGeometry; the follower's local one-shot lives here and
    // needs to be re-armed too so the spinal does not keep a stale
    // torque_alloc_inv built from the transient (pre-convergence) geometry.
    uint64_t cur_formation_rev = unified_controller_->getFormationRevision();
    if (cur_formation_rev != prev_formation_revision_) {
      if (is_leader && formation_observer_) {
	formation_observer_->reset();
	unified_external_wrench_feedback_bias_ready_ = false;
	unified_external_wrench_feedback_bias_samples_ = 0;
	unified_external_wrench_feedback_bias_.setZero();
      }
      if (!is_leader) local_unified_cascade_setup_sent_ = false;
      ROS_INFO("[UnifiedCtrl] id=%d formation_revision %lu → %lu, re-arm cascade one-shot",
               my_id, (unsigned long)prev_formation_revision_, (unsigned long)cur_formation_rev);
      prev_formation_revision_ = cur_formation_rev;
    }
    const Eigen::Vector3d& cog_offset_leader_frame = unified_controller_->getFormationCogOffset();
    Eigen::Vector3d cog_offset_self = cog_offset_leader_frame;
    Eigen::Vector3d module_offset_from_leader;
    Eigen::Matrix3d R_Li;
    if (!is_leader) {
      // Convert leader-frame offset to this module's baselink frame.
      // Rigid assembly ⇒ all modules share the same body orientation, so the
      // formation CoG offset expressed in this module's frame is simply
      // (leader→formation_CoG) − (leader→my_CoG), all in the common orientation.
      markUnifiedDebugStage("follower_tf_lookup_enter");
      const bool offset_ok =
        unified_controller_->getModuleBodyOffsetFromLeader(
            my_id, module_offset_from_leader);
      const bool rotation_ok =
        unified_controller_->getModuleRotationFromLeader(
            my_id, R_Li);

      if (// unified_controller_->getModuleBodyOffsetFromLeader(
          //     my_id, module_offset_from_leader
	  offset_ok && rotation_ok) {
      // cog_offset_self -= module_offset_from_leader;
      cog_offset_self =R_Li.transpose() *(cog_offset_leader_frame -module_offset_from_leader);
      markUnifiedDebugStage("follower_tf_lookup_ok");
      } else {
        // Soft fallback: keep leader-frame offset. One-frame positional bias is
        // vastly safer than a full thrust drop-out from early-return. The next
        // frame will retry.
        markUnifiedDebugStage("follower_tf_lookup_failed");
        ROS_WARN_THROTTLE(
            1.0,
            "[UnifiedCtrl FOLLOWER id=%d] body-frame module offset unavailable; "
            "falling back to leader-frame formation offset",
            my_id);
      }
    }
    markUnifiedDebugStage("formation_offset_ready");

    // ---- Phase B follower override --------------------------------------
    // In unified mode the follower must derive its module reference from the
    // leader's broadcast so all modules close the same formation target, even
    // if a local navigator command is late, absent, or expressed in a different
    // intermediate frame.
    //
    //   delta_body = (leader_baselink → formation_CoG) − (follower_baselink → formation_CoG)
    //              = follower_baselink → leader_baselink   [shared body frame]
    //   p_follower = p_leader + R_baselink_target * delta_body
    //   v_follower = v_leader + ω × (R_baselink_target * delta_body)
    //   a_follower = a_leader + α × Δworld + ω × (ω × Δworld)
    // For the leader itself this branch is skipped (its own navigator already
    // holds the correct setpoint). If no leader message has arrived yet, we
    // fall back to the navigator value (bounded transient at first frame).
    if (!is_leader && unified_reference_snapshot_fresh) {
      markUnifiedDebugStage("follower_reference_enter");
      const tf::Vector3& lt_pos     = leader_target_pos_snapshot;
      const tf::Vector3& lt_vel     = leader_target_vel_snapshot;
      const tf::Vector3& lt_acc     = leader_target_acc_snapshot;
      const tf::Vector3& lt_rpy     = leader_target_rpy_snapshot;
      const tf::Vector3& lt_final_baselink_rpy = leader_final_target_baselink_rpy_snapshot;
      const tf::Vector3& lt_omega   = leader_target_omega_snapshot;
      const tf::Vector3& lt_ang_acc = leader_target_ang_acc_snapshot;

      // Recompute target_rot with leader's RPY (rigid assembly ⇒ shared orientation).
      // target_rpy_ = lt_rpy;
      // target_rot.setRPY(target_rpy_.x(), target_rpy_.y(), target_rpy_.z());
      // target_baselink_rpy = lt_final_baselink_rpy;
      // target_baselink_rpy.setZ(target_rpy_.z());
      // target_baselink_rot.setRPY(target_baselink_rpy.x(),
      //                            target_baselink_rpy.y(),
      //                            target_baselink_rpy.z());

      // tf::Vector3 delta_body(cog_offset_leader_frame.x() - cog_offset_self.x(),
      //                        cog_offset_leader_frame.y() - cog_offset_self.y(),
      //                        cog_offset_leader_frame.z() - cog_offset_self.z());
      // tf::Vector3 delta_world      = target_baselink_rot * delta_body;
      // LEADERの目標body姿勢
      tf::Matrix3x3 leader_target_body_rot;
      leader_target_body_rot.setRPY(
				    lt_final_baselink_rpy.x(),
				    lt_final_baselink_rpy.y(),
				    lt_rpy.z());

      // R_Li: FOLLOWER body → LEADER body
      tf::Matrix3x3 R_Li_tf;
      tf::matrixEigenToTF(R_Li, R_Li_tf);

      // FOLLOWERの目標body姿勢
      target_baselink_rot =
	leader_target_body_rot * R_Li_tf;

      // FOLLOWERの目標仮想CoG姿勢
      target_rot =
	target_baselink_rot *
	tf::Matrix3x3(cog2baselink_rot).inverse();

      double roll, pitch, yaw;
      target_rot.getRPY(roll, pitch, yaw);
      target_rpy_.setValue(roll, pitch, yaw);
      // module_offset_from_leader はLEADER body座標系
      tf::Vector3 delta_body(
			     module_offset_from_leader.x(),
			     module_offset_from_leader.y(),
			     module_offset_from_leader.z());

      // LEADERの目標姿勢でworld座標系へ変換
      tf::Vector3 delta_world =
	leader_target_body_rot * delta_body;
      
      tf::Vector3 lt_omega_world   = target_rot * lt_omega;
      tf::Vector3 lt_ang_acc_world = target_rot * lt_ang_acc;

      // target_pos_ = lt_pos + delta_world;
      // target_vel_ = lt_vel + lt_omega_world.cross(delta_world);
      // target_acc_ = lt_acc + lt_ang_acc_world.cross(delta_world)
      //             + lt_omega_world.cross(lt_omega_world.cross(delta_world));
      // Module CoG position target
      target_pos_ = lt_pos + delta_world;

      // Formation CoG velocity/acceleration targets
      target_vel_ = lt_vel;
      target_acc_ = lt_acc;

      target_omega    = lt_omega;
      target_omega_   = cog_rot.inverse() * target_rot * target_omega;
      target_ang_acc_ = lt_ang_acc;
      markUnifiedDebugStage("follower_reference_ready");
    }
    //add
    double yaw_err = std::atan2(
    std::sin(target_rpy_.z() - rpy_.z()),
    std::cos(target_rpy_.z() - rpy_.z())
);

ROS_WARN_THROTTLE(
    1.0,
    "[UnifiedYawDiag] id=%d nav=%d "
    "target_yaw=%.3f measured_yaw=%.3f "
    "error=%.3f",
    my_id,
    navigator_->getNaviState(),
    target_rpy_.z(),
    rpy_.z(),
    yaw_err
);
    tf::Vector3 offset_body(cog_offset_self.x(), cog_offset_self.y(), cog_offset_self.z());
    // The formation geometry is rigidly attached to the physical baselink.
    // cog_rot is the virtual control-frame attitude and intentionally remains
    // near level while desire_coordinate tilts the assembled body.
    tf::Vector3 offset_world = baselink_rot * offset_body;
    tf::Vector3 formation_pos = pos_ + offset_world;
    tf::Vector3 omega_world = cog_rot * omega_;
    tf::Vector3 formation_vel = vel_ + omega_world.cross(offset_world);
    tf::Vector3 target_formation_pos = target_pos_ + target_baselink_rot * offset_body;
    markUnifiedDebugStage("formation_kinematics_ready");

    if (is_leader) {
      std::map<int, Eigen::VectorXd> observer_wrenches;
      std::map<int, double> observer_stamps;
      std::map<int, std::string> observer_frames;
      {
        std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
        observer_wrenches = est_wrench_list_;
        observer_stamps = est_wrench_receipt_stamps_;
        observer_frames = est_wrench_frame_ids_;
      }

      Eigen::VectorXd module_observer_spatial_sum;
      std::string module_observer_status;
      if (computeFormationSpatialWrenchSum(
              observer_wrenches, observer_stamps, observer_frames,
              module_observer_spatial_sum, module_observer_status)) {
        publishSpatialWrench(module_observer_spatial_sum_pub_,
                             module_observer_spatial_sum);
      }
      publishSpatialSumStatus(
          module_observer_spatial_sum_status_pub_,
          module_observer_spatial_sum_status_,
          "module_observer_spatial_sum", module_observer_status);

    }

    tf::Vector3 formation_rpy = rpy_;
    tf::Vector3 formation_rp_error(target_rpy_.x() - rpy_.x(),
                                   target_rpy_.y() - rpy_.y(),
                                   0.0);
    Eigen::Vector2d formation_rp_weight_sum = Eigen::Vector2d::Zero();
    const bool formation_rp_error_ready =
        is_leader && computeFormationRpError(target_rpy_, formation_rpy,
                                             formation_rp_error,
                                             formation_rp_weight_sum);
    if (formation_rp_error_ready) {
      ROS_DEBUG_THROTTLE(
          2.0,
          "[UnifiedCtrl RP-I] id=%d formation_err=(%.4f,%.4f) formation_rp=(%.4f,%.4f) weights=(%.4f,%.4f)",
          my_id, formation_rp_error.x(), formation_rp_error.y(),
          formation_rpy.x(), formation_rpy.y(),
          formation_rp_weight_sum.x(), formation_rp_weight_sum.y());
    }

    // --- Position PID (X/Y/Z) with formation CoG ---
    double du = ros::Time::now().toSec() - control_timestamp_;
    if (du < 0.0) du = 0.0;
    if (du > 0.1) du = 0.1;  // clamp callback-stall gaps so PID-D and FF integrators stay sane

    // Unified mode has a single task-wrench path: formation_desired_wrench_
    // is tracked as a weighted QP task objective. Keep PID persistent FF clear
    // so the same external wrench cannot be injected twice.
    pid_controllers_.at(X).setPersistentFF(0.0);
    pid_controllers_.at(Y).setPersistentFF(0.0);
    pid_controllers_.at(Z).setPersistentFF(0.0);
    pid_controllers_.at(ROLL).setPersistentFF(0.0);
    pid_controllers_.at(PITCH).setPersistentFF(0.0);
    pid_controllers_.at(YAW).setPersistentFF(0.0);

    Eigen::VectorXd formation_wrench_cmd;
    Eigen::VectorXd formation_wrench_weights_cmd;
    Eigen::VectorXd observer_feedback_wrench_cmd = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd observer_feedback_wrench_weights_cmd = Eigen::VectorXd::Zero(6);
    double formation_wrench_stamp = -1.0;
    double formation_wrench_weights_stamp = -1.0;
    markUnifiedDebugStage("task_wrench_lock_enter");
    {
      std::lock_guard<std::mutex> lock(unified_wrench_state_mutex_);
      formation_wrench_cmd = formation_desired_wrench_;
      formation_wrench_stamp = formation_desired_wrench_timestamp_;
      formation_wrench_weights_cmd = formation_desired_wrench_weights_;
      formation_wrench_weights_stamp = formation_desired_wrench_weights_timestamp_;
    }
    markUnifiedDebugStage("task_wrench_lock_exit");
    const double task_now = ros::Time::now().toSec();
    const bool formation_wrench_fresh =
        formation_wrench_stamp > 0.0 &&
        (desired_wrench_timeout_ <= 0.0 ||
         task_now - formation_wrench_stamp <= desired_wrench_timeout_);
    const bool formation_wrench_weights_fresh =
        formation_wrench_weights_stamp > 0.0 &&
        (desired_wrench_timeout_ <= 0.0 ||
         task_now - formation_wrench_weights_stamp <= desired_wrench_timeout_);
    if (navigator_->getForceLandingFlag() || !formation_wrench_fresh) {
      formation_wrench_cmd.setZero();
      formation_wrench_weights_cmd = Eigen::VectorXd();
    } else if (!formation_wrench_weights_fresh || formation_wrench_weights_cmd.size() != 6) {
      formation_wrench_weights_cmd = Eigen::VectorXd();
    }
    constexpr int kExtWrenchFeedbackBiasReadySamples = 40;
    constexpr double kExtWrenchFeedbackBiasAlpha = 0.05;
    if (!is_leader && unified_reference_snapshot_fresh &&
        unified_reference_desired_wrench_snapshot.size() == 6 &&
        !navigator_->getForceLandingFlag()) {
      formation_wrench_cmd = unified_reference_desired_wrench_snapshot;
      if (unified_reference_desired_wrench_weights_snapshot.size() == 6 &&
          unified_reference_desired_wrench_weights_snapshot.maxCoeff() > 0.0) {
        formation_wrench_weights_cmd =
            unified_reference_desired_wrench_weights_snapshot;
      } else if (!formation_wrench_weights_fresh ||
                 formation_wrench_weights_cmd.size() != 6) {
        formation_wrench_weights_cmd = Eigen::VectorXd();
      }
      if (unified_reference_observer_feedback_wrench_snapshot.size() == 6 &&
          unified_reference_observer_feedback_wrench_snapshot.allFinite()) {
        observer_feedback_wrench_cmd =
            unified_reference_observer_feedback_wrench_snapshot;
      }
      if (unified_reference_observer_feedback_wrench_weights_snapshot.size() == 6 &&
          unified_reference_observer_feedback_wrench_weights_snapshot.allFinite()) {
        observer_feedback_wrench_weights_cmd =
            unified_reference_observer_feedback_wrench_weights_snapshot;
      }
    }
    const bool explicit_task_wrench_active =
        formation_wrench_cmd.size() == 6 &&
        formation_wrench_cmd.allFinite() &&
        formation_wrench_cmd.norm() > 1e-3;
    Eigen::VectorXd formation_wrench_cmd_cog = formation_wrench_cmd;
    if (explicit_task_wrench_active) {
      const Eigen::Matrix3d cog_from_body =
          robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();
      formation_wrench_cmd_cog.head(3) =
          cog_from_body * formation_wrench_cmd.head(3);
      formation_wrench_cmd_cog.tail(3) =
          cog_from_body * formation_wrench_cmd.tail(3);
    }

    const int observer_feedback_nav_state = navigator_->getNaviState();
    const bool observer_feedback_nav_ready =
        observer_feedback_nav_state == aerial_robot_navigation::HOVER_STATE;
    const tf::Vector3 observer_feedback_pos_err =
        target_formation_pos - formation_pos;
    const tf::Vector3 observer_feedback_vel_err =
        target_vel_ - formation_vel;
    const double observer_feedback_pos_xy =
        std::hypot(observer_feedback_pos_err.x(), observer_feedback_pos_err.y());
    const double observer_feedback_vel_xy =
        std::hypot(observer_feedback_vel_err.x(), observer_feedback_vel_err.y());
    const bool observer_feedback_settled =
        observer_feedback_pos_xy <= unified_external_wrench_feedback_settle_pos_ &&
        std::abs(observer_feedback_pos_err.z()) <=
            unified_external_wrench_feedback_settle_pos_ &&
        observer_feedback_vel_xy <= unified_external_wrench_feedback_settle_vel_ &&
        std::abs(observer_feedback_vel_err.z()) <=
            unified_external_wrench_feedback_settle_vel_;
    const bool spinal_input_ready = unified_controller_->spinalObserverInputReady();
    if (is_leader && !spinal_input_ready && formation_observer_) {
      if (!pwm_observer_paused_) {
        formation_observer_->reset();
        unified_external_wrench_feedback_bias_ready_ = false;
        unified_external_wrench_feedback_bias_samples_ = 0;
        unified_external_wrench_feedback_bias_.setZero();
        pwm_observer_paused_ = true;
      }
      ROS_WARN_THROTTLE(2.0, "[SpinalObserver] missing/stale/clipped PWM-derived thrust; observer paused");
    }
    const bool observer_feedback_base_ready = spinal_input_ready &&
        is_leader &&
        unified_external_wrench_feedback_ &&
        unified_external_wrench_feedback_gain_ > 0.0 &&
        formation_observer_ &&
        formation_observer_->isActive() &&
        formation_observer_->isInitialized() &&
        observer_feedback_nav_ready &&
        !navigator_->getForceLandingFlag();
    if ((!observer_feedback_nav_ready || navigator_->getForceLandingFlag()) &&
        unified_external_wrench_feedback_bias_samples_ > 0) {
      unified_external_wrench_feedback_bias_ready_ = false;
      unified_external_wrench_feedback_bias_samples_ = 0;
      unified_external_wrench_feedback_bias_ = Eigen::VectorXd::Zero(6);
    }
    if (observer_feedback_base_ready && !explicit_task_wrench_active &&
        !unified_external_wrench_feedback_bias_ready_) {
      const Eigen::VectorXd est_external_wrench =
          formation_observer_->getEstExternalWrench6D();
      if (!observer_feedback_settled) {
        unified_external_wrench_feedback_bias_samples_ = 0;
        unified_external_wrench_feedback_bias_ = Eigen::VectorXd::Zero(6);
      } else if (est_external_wrench.size() == 6 && est_external_wrench.allFinite()) {
        if (unified_external_wrench_feedback_bias_samples_ == 0 ||
            unified_external_wrench_feedback_bias_.size() != 6) {
          unified_external_wrench_feedback_bias_ = est_external_wrench;
        } else {
          unified_external_wrench_feedback_bias_ =
              (1.0 - kExtWrenchFeedbackBiasAlpha) *
              unified_external_wrench_feedback_bias_ +
              kExtWrenchFeedbackBiasAlpha * est_external_wrench;
        }
        unified_external_wrench_feedback_bias_samples_++;
        unified_external_wrench_feedback_bias_ready_ =
            unified_external_wrench_feedback_bias_samples_ >=
            kExtWrenchFeedbackBiasReadySamples;
      }
    }
    // Mass/CoG model-error estimate from the formation observer estimate.
    // Only meaningful in quiet level hover (gravity-only assumption; wrench in
    // assembly_cog control frame ~ world at level hover):
    //   f_z   = -dm * g            -> dm  = -f_z / g
    //   tau_x = -r_y * m_true * g  -> r_y = -tau_x / (m_true * g)
    //   tau_y = +r_x * m_true * g  -> r_x = +tau_y / (m_true * g)
    // Gravity cannot produce f_x, f_y, tau_z: those residuals are published
    // as-is and indicate non-gravity model errors (gimbal zero offset, rotor
    // asymmetry, thrust-curve mismatch, ...). Uses the LIVE observer output
    // (not the frozen feedback bias): the observer torque channel needs
    // ~30-40 s after takeoff to converge, so read this topic once it settles.
    if (is_leader && unified_controller_ && spinal_input_ready &&
        !unified_controller_->onlinePayloadUpdating() &&
        !payload_model_step &&
        formation_observer_ && formation_observer_->isActive() &&
        formation_observer_->isInitialized()) {
      const Eigen::VectorXd est = formation_observer_->getEstExternalWrench6D();
      if (est.size() == 6 && est.allFinite()) {
        const double g = aerial_robot_estimation::G;
        const double model_mass = unified_controller_->getFormationMass();
        const double delta_mass = -est(2) / g;
        const double true_weight = (model_mass + delta_mass) * g;
	const Eigen::Vector3d model_cog = robot_model_->getCogDesireOrientation<Eigen::Matrix3d>() * unified_controller_->getFormationCogOffset();
        std_msgs::Float32MultiArray model_error_msg;
        model_error_msg.data = {
          static_cast<float>(delta_mass),
          static_cast<float>(true_weight > 1e-6 ? est(4) / true_weight : 0.0),
          static_cast<float>(true_weight > 1e-6 ? -est(3) / true_weight : 0.0),
          static_cast<float>(est(0)),
          static_cast<float>(est(1)),
          static_cast<float>(est(5)),
          static_cast<float>(model_mass),
	  static_cast<float>(model_cog.x()),
	  static_cast<float>(model_cog.y()),
	  static_cast<float>(model_cog.z())
	};
        model_error_estimate_pub_.publish(model_error_msg);
      }
    }
    if (is_leader &&
        unified_external_wrench_feedback_ &&
        unified_external_wrench_feedback_gain_ > 0.0 &&
        formation_observer_ &&
        formation_observer_->isActive() &&
        formation_observer_->isFfReady() &&
        unified_external_wrench_feedback_task_weight_ > 0.0 &&
        observer_feedback_nav_ready &&
        observer_feedback_settled &&
        !navigator_->getForceLandingFlag() &&
        unified_external_wrench_feedback_bias_ready_ &&
        unified_external_wrench_feedback_bias_.size() == 6) {
      const Eigen::VectorXd est_external_wrench =
          formation_observer_->getEstExternalWrench6D();
      if (est_external_wrench.size() == 6 && est_external_wrench.allFinite()) {
        Eigen::VectorXd feedback_est_wrench =
            est_external_wrench - unified_external_wrench_feedback_bias_;
        if (explicit_task_wrench_active) {
          // The observer estimates the REACTION wrench (environment on robot),
          // which for a perfectly realized task equals -formation_wrench_cmd
          // (the wrench the robot applies). The task-expected component is
          // therefore removed by ADDING the command. Subtracting it instead
          // produced res ~ -(reaction + command) ~ -1.8*ff and a positive
          // push-harder feedback of ~ +0.36*ff (2026-07-03 bag, t=66.4:
          // est_x=-33.0, cmd_x=+39.2, res_x=-70.2 -> fb_x=+14N).
          feedback_est_wrench += formation_wrench_cmd_cog;
        }
        observer_feedback_wrench_cmd =
            -unified_external_wrench_feedback_gain_ *
            formation_observer_->getFfRampFactor() *
            feedback_est_wrench;
        observer_feedback_wrench_weights_cmd =
            Eigen::VectorXd::Constant(
                6, unified_external_wrench_feedback_task_weight_);
        ROS_INFO_THROTTLE(
          1.0,
          "[UnifiedCtrl ExtWrenchFB] id=%d nav=%d gain=%.3f ramp=%.3f "
            "w=%.3f settled=%d explicit=%d pos_xy=%.3f vel_xy=%.3f bias_samples=%d "
            "est=(%.2f,%.2f,%.2f,%.3f,%.3f,%.3f) "
            "bias=(%.2f,%.2f,%.2f,%.3f,%.3f,%.3f) "
            "task=(%.2f,%.2f,%.2f,%.3f,%.3f,%.3f) "
            "res=(%.2f,%.2f,%.2f,%.3f,%.3f,%.3f) "
            "fb=(%.2f,%.2f,%.2f,%.3f,%.3f,%.3f)",
          my_id, observer_feedback_nav_state,
          unified_external_wrench_feedback_gain_,
          formation_observer_->getFfRampFactor(),
          unified_external_wrench_feedback_task_weight_,
          observer_feedback_settled ? 1 : 0,
          explicit_task_wrench_active ? 1 : 0,
          observer_feedback_pos_xy,
          observer_feedback_vel_xy,
          unified_external_wrench_feedback_bias_samples_,
          est_external_wrench(0), est_external_wrench(1),
          est_external_wrench(2), est_external_wrench(3),
            est_external_wrench(4), est_external_wrench(5),
            unified_external_wrench_feedback_bias_(0),
            unified_external_wrench_feedback_bias_(1),
            unified_external_wrench_feedback_bias_(2),
            unified_external_wrench_feedback_bias_(3),
            unified_external_wrench_feedback_bias_(4),
            unified_external_wrench_feedback_bias_(5),
            explicit_task_wrench_active ? formation_wrench_cmd_cog(0) : 0.0,
            explicit_task_wrench_active ? formation_wrench_cmd_cog(1) : 0.0,
            explicit_task_wrench_active ? formation_wrench_cmd_cog(2) : 0.0,
            explicit_task_wrench_active ? formation_wrench_cmd_cog(3) : 0.0,
            explicit_task_wrench_active ? formation_wrench_cmd_cog(4) : 0.0,
            explicit_task_wrench_active ? formation_wrench_cmd_cog(5) : 0.0,
            feedback_est_wrench(0), feedback_est_wrench(1),
            feedback_est_wrench(2), feedback_est_wrench(3),
            feedback_est_wrench(4), feedback_est_wrench(5),
            observer_feedback_wrench_cmd(0), observer_feedback_wrench_cmd(1),
            observer_feedback_wrench_cmd(2), observer_feedback_wrench_cmd(3),
            observer_feedback_wrench_cmd(4), observer_feedback_wrench_cmd(5));
      }
    }
    if (unified_controller_->onlinePayloadUpdating() ||
	payload_model_step) {
      observer_feedback_wrench_cmd.setZero();
      observer_feedback_wrench_weights_cmd.setZero();
    }
    if (!spinal_input_ready || unified_controller_->onlinePayloadUpdating() || payload_model_step) {
      observer_feedback_wrench_cmd.setZero();
      observer_feedback_wrench_weights_cmd.setZero();
    }
    markUnifiedDebugStage("position_pid_enter");
    switch (navigator_->getXyControlMode()) {
      case aerial_robot_navigation::POS_CONTROL_MODE:
        pid_controllers_.at(X).update(target_formation_pos.x() - formation_pos.x(), du,
                                      target_vel_.x() - formation_vel.x(), target_acc_.x());
        pid_controllers_.at(Y).update(target_formation_pos.y() - formation_pos.y(), du,
                                      target_vel_.y() - formation_vel.y(), target_acc_.y());
        break;
      case aerial_robot_navigation::VEL_CONTROL_MODE:
        pid_controllers_.at(X).update(0, du, target_vel_.x() - formation_vel.x(), target_acc_.x());
        pid_controllers_.at(Y).update(0, du, target_vel_.y() - formation_vel.y(), target_acc_.y());
        break;
      case aerial_robot_navigation::ACC_CONTROL_MODE:
        pid_controllers_.at(X).update(0, du, 0, target_acc_.x());
        pid_controllers_.at(Y).update(0, du, 0, target_acc_.y());
        break;
      default: break;
    }
    if (navigator_->getForceLandingFlag()) {
      pid_controllers_.at(X).reset();
      pid_controllers_.at(Y).reset();
    }

    double err_z = target_formation_pos.z() - formation_pos.z();
    double err_v_z = target_vel_.z() - formation_vel.z();
    double z_p_limit = pid_controllers_.at(Z).getLimitP();
    if (navigator_->getForceLandingFlag()) {
      pid_controllers_.at(Z).setLimitP(0);
      err_z = force_landing_descending_rate_;
      err_v_z = 0;
      target_acc_.setZ(0);
    }
    // [Fix C] sec(tilt) compensation: with non-zero baselink tilt the world-frame
    // vertical lift component drops by cos(roll)*cos(pitch). Scale the Z position
    // error so the outer PID commands enough total thrust to recover the world-Z
    // setpoint. A floor of 0.5 prevents divergence near 60 deg tilt.
    {
      const double tilt_cos = std::max(std::cos(rpy_.x()) * std::cos(rpy_.y()), 0.5);
      err_z /= tilt_cos;
    }
    pid_controllers_.at(Z).update(err_z, du, err_v_z, target_acc_.z());

    if (navigator_->getForceLandingFlag()) {
      pid_controllers_.at(Z).setLimitP(z_p_limit);
      pid_controllers_.at(Z).setErrP(0);
    }
    markUnifiedDebugStage("position_pid_exit");

    // --- Attitude PID (Roll/Pitch/Yaw) ---
    markUnifiedDebugStage("attitude_pid_enter");
    if (!start_rp_integration_) {
      if (pos_.z() - navigator_->getInitHeight() > start_rp_integration_height_) {
        start_rp_integration_ = true;
        spinal::FlightConfigCmd flight_config_cmd;
        flight_config_cmd.cmd = spinal::FlightConfigCmd::INTEGRATION_CONTROL_ON_CMD;
        navigator_->getFlightConfigPublisher().publish(flight_config_cmd);
        ROS_INFO("[UnifiedCtrl] id=%d start roll/pitch I control (height threshold passed)", my_id);
      }
    }
    // Rigid formation: roll/pitch integral torque is a formation-level slow
    // state. The leader integrates the inertia-weighted formation RP error;
    // followers keep local P/D state fresh, but reuse only this slow I-term.
    const bool use_formation_rp_i =
        !is_leader &&
        unified_reference_snapshot_fresh &&
        unified_reference_wrench_acc_snapshot.size() == 6 &&
        unified_reference_wrench_acc_snapshot.allFinite();
    double du_rp = du;
    if (!start_rp_integration_ || use_formation_rp_i) du_rp = 0;
    const double roll_err_for_pid =
        formation_rp_error_ready ? formation_rp_error.x()
                                 : target_rpy_.x() - rpy_.x();
    const double pitch_err_for_pid =
        formation_rp_error_ready ? formation_rp_error.y()
                                 : target_rpy_.y() - rpy_.y();

    // v5: Restored outer R/P PID. Mirrors beetle independent-mode
    // (gimbal_calc_in_fc=true && i_term_rp_calc_in_pc=true): PC runs full
    // P+I+D update each frame, but only the I-term is fed into
    // target_wrench_acc(3,4); spinal owns the high-bandwidth P+D inner loop.
    // The PC P-/D-term states are still maintained for clean exit to
    // independent hover (no discontinuity).
    pid_controllers_.at(ROLL).update(roll_err_for_pid, du_rp,
                                     target_omega_.x() - omega_.x(), target_ang_acc_.x());
    pid_controllers_.at(PITCH).update(pitch_err_for_pid, du_rp,
                                      target_omega_.y() - omega_.y(), target_ang_acc_.y());
    if (navigator_->getForceLandingFlag()) {
      pid_controllers_.at(ROLL).reset();
      pid_controllers_.at(PITCH).reset();
    }

    double err_yaw = angles::shortest_angular_distance(rpy_.z(), target_rpy_.z());
    double err_omega_z = target_omega_.z() - omega_.z();
    if (!need_yaw_d_control_) err_omega_z = target_omega_.z();
    pid_controllers_.at(YAW).update(err_yaw, du, err_omega_z, target_ang_acc_.z());

    control_timestamp_ = ros::Time::now().toSec();
    markUnifiedDebugStage("attitude_pid_exit");

    // Local warmup (same on leader and follower)
    if (unified_reference_warmup_count_ < unified_reference_warmup_frames_) {
      if (navigator_->getNaviState() != aerial_robot_navigation::TAKEOFF_STATE) {
        pid_controllers_.at(Z).setErrI(pid_controllers_.at(Z).getPrevErrI());
        pid_controllers_.at(X).setErrI(pid_controllers_.at(X).getPrevErrI());
        pid_controllers_.at(Y).setErrI(pid_controllers_.at(Y).getPrevErrI());
      }
      unified_reference_warmup_count_++;
    }

    // --- Build 6-DOF target wrench in acceleration space ---
    markUnifiedDebugStage("target_wrench_build_enter");
    tf::Matrix3x3 uav_rot = estimator_->getOrientation(Frame::COG, estimate_mode_);
    //add
    if (!is_leader) {
    Eigen::Matrix3d R_Li;
    if (!unified_controller_->getModuleRotationFromLeader(
            my_id, R_Li)) {
        ROS_ERROR_THROTTLE(
            1.0,
            "[UnifiedCtrl] Cannot obtain module rotation");
        return;
    }

    const Eigen::Matrix3d D =
        robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();

    Eigen::Matrix3d R_W_Ci;
    tf::matrixTFToEigen(uav_rot, R_W_Ci);

    // Follower CoG姿勢をLeader CoG姿勢へ変換
    const Eigen::Matrix3d R_W_CL =
        R_W_Ci * D * R_Li.transpose() * D.transpose();

    tf::matrixEigenToTF(R_W_CL, uav_rot);
}
    tf::Vector3 target_acc_w(pid_controllers_.at(X).result(),
                             pid_controllers_.at(Y).result(),
                             pid_controllers_.at(Z).result());
    tf::Vector3 target_acc_cog = uav_rot.inverse() * target_acc_w;
    Eigen::VectorXd target_wrench_acc = Eigen::VectorXd::Zero(6);
    target_wrench_acc.head(3) = Eigen::Vector3d(target_acc_cog.x(), target_acc_cog.y(), target_acc_cog.z());
    Eigen::VectorXd priority_wrench_acc = Eigen::VectorXd::Zero(6);
    if (use_formation_rp_i) {
      target_wrench_acc(3) = unified_reference_wrench_acc_snapshot(3);
      target_wrench_acc(4) = unified_reference_wrench_acc_snapshot(4);
    } else {
      target_wrench_acc(3) = pid_controllers_.at(ROLL).getITerm();
      target_wrench_acc(4) = pid_controllers_.at(PITCH).getITerm();
    }
    double yaw_pid_raw = pid_controllers_.at(YAW).result();
    target_wrench_acc(5) = yaw_in_allocation_ ? yaw_pid_raw : 0.0;

    // Gravity FF with takeoff ramp. This stays soft-only so HOVER can still use
    // Z PID feedback to recover altitude instead of being hard-clamped near g.
    {
      tf::Vector3 gravity_w(0, 0, aerial_robot_estimation::G);
      tf::Vector3 gravity_cog = uav_rot.inverse() * gravity_w;
      double gravity_ramp = 1.0;
      if (navigator_->getNaviState() == aerial_robot_navigation::TAKEOFF_STATE) {
        constexpr int GRAVITY_RAMP_FRAMES = 40;
        gravity_ramp = std::min(static_cast<double>(unified_transition_count_) / GRAVITY_RAMP_FRAMES, 1.0);
      }
      //target_wrench_acc.head(3) += gravity_ramp * Eigen::Vector3d(gravity_cog.x(), gravity_cog.y(), gravity_cog.z());
    }

    // Spidar-style hover band: stabilize lateral force and roll/pitch moment
    // first, while leaving Fz/yaw and explicit task-priority axes to the normal
    // tracking path. The QP skips any row already claimed by task priority.
    if (navigator_->getNaviState() == aerial_robot_navigation::HOVER_STATE &&
        !navigator_->getForceLandingFlag()) {
      priority_wrench_acc(0) = target_wrench_acc(0);
      priority_wrench_acc(1) = target_wrench_acc(1);
      priority_wrench_acc(3) = target_wrench_acc(3);
      priority_wrench_acc(4) = target_wrench_acc(4);
    }

    setTargetWrenchAccCog(target_wrench_acc);
    markUnifiedDebugStage("target_wrench_build_exit");

    // --- Run unified 6-DOF allocation ---
    markUnifiedDebugStage("allocation_prepare_enter");
    unified_controller_->clearFormationModelOverride();
    unified_controller_->setCommandTargetRPY(target_rpy_);
    const double alloc_start = ros::Time::now().toSec();
    const double since_pub_before_alloc =
        (last_unified_command_pub_time_ >= 0.0)
            ? alloc_start - last_unified_command_pub_time_ : -1.0;
    markUnifiedDebugStage("allocation_solve_enter");
    bool ok = unified_controller_->computeUnifiedAllocation(
        target_wrench_acc, formation_wrench_cmd, yaw_pid_raw,
        priority_wrench_acc, formation_wrench_weights_cmd,
        observer_feedback_wrench_cmd, observer_feedback_wrench_weights_cmd);
    markUnifiedDebugStage(ok ? "allocation_solve_ok" : "allocation_solve_failed");
    const double alloc_end = ros::Time::now().toSec();
    const int local_module_state = beetle_navigator_->getModuleState();
    ROS_DEBUG_THROTTLE(
        5.0,
        "[UnifiedCtrl Cmd] id=%d role=%s stage=after_alloc ok=%d nav=%d "
        "module_state=%d alloc_ms=%.2f since_pub=%.3f "
        "wrench_acc=(%.2f,%.2f,%.2f,%.3f,%.3f,%.3f) yaw_raw=%.3f",
        my_id, is_leader ? "LEADER" : "FOLLOWER", ok ? 1 : 0,
        navigator_->getNaviState(), local_module_state,
        1000.0 * (alloc_end - alloc_start), since_pub_before_alloc,
        target_wrench_acc(0), target_wrench_acc(1), target_wrench_acc(2),
        target_wrench_acc(3), target_wrench_acc(4), target_wrench_acc(5),
        yaw_pid_raw);
    logFollowerAllocationImbalance(target_wrench_acc,
                                   1000.0 * (alloc_end - alloc_start),
                                   since_pub_before_alloc,
                                   ok);
    if (!ok) {
      publishUnifiedHeartbeat("allocation_failed", alloc_end, true);
      ROS_WARN_THROTTLE(
          0.2,
          "[UnifiedCtrl Cmd] id=%d role=%s stage=allocation_failed nav=%d "
          "module_state=%d since_pub=%.3f",
          my_id, is_leader ? "LEADER" : "FOLLOWER",
          navigator_->getNaviState(), local_module_state, since_pub_before_alloc);
    }

    if (ok) {
      if (!is_leader) {
        markUnifiedDebugStage("cascade_setup_enter");
        sendLocalUnifiedCascadeSetupOnce();
        markUnifiedDebugStage("cascade_setup_exit");
      }
      markUnifiedDebugStage("local_publish_enter");
      publishLocalUnifiedCommand();
      markUnifiedDebugStage("local_publish_exit");
      const double now = ros::Time::now().toSec();
      if (last_unified_torque_alloc_inv_pub_time_ < 0.0 ||
          now - last_unified_torque_alloc_inv_pub_time_ >=
              unified_torque_alloc_inv_pub_interval_) {
        markUnifiedDebugStage("torque_alloc_inv_pub_enter");
        if (publishLocalUnifiedTorqueAllocationMatrixInv()) {
          last_unified_torque_alloc_inv_pub_time_ = now;
        }
        markUnifiedDebugStage("torque_alloc_inv_pub_exit");
      }
      if (is_leader) {
        markUnifiedDebugStage("reference_pub_enter");
        publishUnifiedReference(target_wrench_acc, formation_wrench_cmd,
                                formation_wrench_weights_cmd,
                                observer_feedback_wrench_cmd,
                                observer_feedback_wrench_weights_cmd,
                                yaw_pid_raw);
        markUnifiedDebugStage("reference_pub_exit");
        if (formation_observer_ && formation_observer_->isActive() &&
            !unified_controller_->onlinePayloadUpdating() && !payload_model_step) {
          markUnifiedDebugStage("formation_observer_enter");
          Eigen::Matrix3d cog_rot_eigen;
          tf::matrixTFToEigen(uav_rot, cog_rot_eigen);
          Eigen::Vector3d offset_w(offset_world.x(), offset_world.y(), offset_world.z());
          boost::shared_ptr<sensor_plugin::Imu> imu_handler_obs;
          const auto& imu_handlers = estimator_->getImuHandlers();
          if (!imu_handlers.empty()) {
            imu_handler_obs =
                boost::dynamic_pointer_cast<sensor_plugin::Imu>(imu_handlers.front());
          }

          if (!imu_handler_obs) {
            ROS_WARN_THROTTLE(1.0,
                              "[UnifiedCtrl] Formation observer skipped: IMU handler unavailable");
          } else {
            Eigen::Vector3d vel_leader_w, omega_cog;
            tf::vectorTFToEigen(imu_handler_obs->getFilteredVelCog(), vel_leader_w);
            tf::vectorTFToEigen(imu_handler_obs->getFilteredOmegaCog(), omega_cog);
            Eigen::Vector3d omega_w = cog_rot_eigen * omega_cog;
            Eigen::Vector3d vel_formation_w = vel_leader_w + omega_w.cross(offset_w);
            const int observer_nav_state = navigator_->getNaviState();
            const bool observer_update_nav_ready =
                observer_nav_state == aerial_robot_navigation::TAKEOFF_STATE ||
                observer_nav_state == aerial_robot_navigation::HOVER_STATE ||
                observer_nav_state == aerial_robot_navigation::LAND_STATE;
            const bool observer_feedback_gate_ready =
                observer_nav_state == aerial_robot_navigation::HOVER_STATE;
            formation_observer_->setFfArmed(observer_feedback_gate_ready);
            if (observer_update_nav_ready) {
              const Eigen::Matrix3d observer_cog_from_body =
                  robot_model_->getCogDesireOrientation<Eigen::Matrix3d>();
              const Eigen::Matrix3d formation_inertia_cog =
                  observer_cog_from_body *
                  unified_controller_->getFormationInertia() *
                  observer_cog_from_body.transpose();
              Eigen::VectorXd observer_wrench_cog;
              if (unified_controller_->getObserverWrenchCog(observer_wrench_cog)) {
                formation_observer_->update(
                    unified_controller_->getFormationMass(),
                    formation_inertia_cog,
                    cog_rot_eigen, vel_formation_w, omega_cog,
                    observer_wrench_cog, du);
                pwm_observer_paused_ = false;
              } else {
                // No PC-QP fallback. Reset only on transition into invalid input.
                if (!pwm_observer_paused_) {
                  formation_observer_->reset();
                  unified_external_wrench_feedback_bias_ready_ = false;
                  unified_external_wrench_feedback_bias_samples_ = 0;
                  unified_external_wrench_feedback_bias_.setZero();
                  pwm_observer_paused_ = true;
                }
              }
            }
          }
          markUnifiedDebugStage("formation_observer_exit");
        }
      }
    }

    if (unified_transition_count_ >= 0) unified_transition_count_++;

    ROS_DEBUG_THROTTLE(1.0, "[UnifiedCtrl %s id=%d] wrench_acc=(%.3f,%.3f,%.3f,%.4f,%.4f,%.4f) ok=%d yaw_raw=%.4f",
                       is_leader ? "LEADER" : "FOLLOWER", my_id,
                       target_wrench_acc(0), target_wrench_acc(1), target_wrench_acc(2),
                       target_wrench_acc(3), target_wrench_acc(4), target_wrench_acc(5),
                       ok, yaw_pid_raw);

    // Only leader publishes assembly-debug topics (shared global namespace)
    if (is_leader) {
      markUnifiedDebugStage("assemble_debug_pub_enter");
      publishAssembleDebug(formation_pos, formation_vel,
                           formation_rpy, formation_rp_error,
                           target_formation_pos, ok,
                           target_wrench_acc, formation_wrench_cmd, yaw_pid_raw);
      markUnifiedDebugStage("assemble_debug_pub_exit");
    }
  }

} //namespace aerial_robot_controller

/* plugin registration */
#include <pluginlib/class_list_macros.h>
PLUGINLIB_EXPORT_CLASS(aerial_robot_control::BeetleController, aerial_robot_control::ControlBase);
