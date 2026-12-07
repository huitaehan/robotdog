#include "unitree_legged_sdk/udp.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fcntl.h>
#include <iostream>
#include <thread>
#include <unistd.h>

using namespace UNITREE_LEGGED_SDK;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

int main(int argc, char* argv[]) {
  if (argc != 2 || fcntl(STDIN_FILENO, F_SETFL, O_NONBLOCK) == -1) {
    std::cerr << "Expected a Go1 sport IP and a command pipe.\n";
    return 1;
  }

  // Let the parent close the pipe on Ctrl+C so the final stand frames run.
  std::signal(SIGINT, SIG_IGN);
  UDP udp(HIGHLEVEL, 8090, argv[1], 8082);
  HighCmd command{};
  HighState state{};
  udp.InitCmdData(command);

  // The Python bridge sends one atomic four-float write per input sample.
  std::array<float, 4> input{};
  bool started = false;
  bool armed = false;
  bool rearm_required = false;
  bool had_feedback = false;
  bool steering_ready = false;
  int last_requested_mode = -1;
  int last_reported_mode = -1;
  auto last_input = Clock::now();
  auto last_feedback = Clock::time_point{};
  auto armed_at = Clock::time_point{};
  auto shutdown_at = Clock::time_point::max();

  while (Clock::now() < shutdown_at) {
    const auto now = Clock::now();
    if (armed && now - last_input >= 250ms) {
      armed = false;
      rearm_required = true;
    }

    if (shutdown_at == Clock::time_point::max()) {
      std::array<float, 4> sample{};
      const auto bytes = read(STDIN_FILENO, sample.data(), sizeof(sample));
      if (bytes == sizeof(sample)) {
        input = sample;
        last_input = now;
        if (input[0] != 1.0f) {
          armed = false;
          rearm_required = false;
        } else if (!armed && !rearm_required) {
          started = true;
          armed = true;
          armed_at = now;
          steering_ready = false;
        }
      } else if (bytes >= 0 || (errno != EAGAIN && errno != EINTR)) {
        armed = false;
        shutdown_at = started ? now + 500ms : now;
      }
    }

    const auto received = udp.udpState.RecvCount;
    const auto crc_errors = udp.udpState.RecvCRCError;
    const auto flag_errors = udp.udpState.FlagError;
    udp.Recv();
    if (udp.udpState.RecvCount != received && udp.udpState.RecvCRCError == crc_errors &&
        udp.udpState.FlagError == flag_errors) {
      last_feedback = now;
      udp.GetRecv(state);
      if (state.mode != last_reported_mode) {
        last_reported_mode = state.mode;
        std::cerr << "Go1 reported mode " << last_reported_mode
                  << ", body height " << state.bodyHeight << " m.\n";
      }
    }
    const bool feedback = last_feedback != Clock::time_point{} && now - last_feedback < 250ms;
    if (feedback != had_feedback) {
      std::cerr << (feedback ? "Go1 feedback received.\n" : "Go1 feedback lost.\n");
      had_feedback = feedback;
      if (!feedback) {
        armed = false;
        rearm_required = true;
      }
    }

    if (started) {
      const bool rising = armed && now - armed_at < 2s;
      command.mode = rising ? 6 : 1;  // Position stand-up, then hold stance.
      command.gaitType = 0;
      command.velocity[0] = 0;
      command.velocity[1] = 0;
      command.yawSpeed = 0;
      const auto forward = input[1];
      const auto lateral = input[2];
      const auto yaw = input[3];
      const bool neutral = forward == 0 && lateral == 0 && yaw == 0;
      if (armed && feedback && !rising && neutral) {
        steering_ready = true;
      }
      if (armed && feedback && steering_ready && !neutral &&
          std::abs(forward) <= 0.15f && std::abs(lateral) <= 0.10f &&
          std::abs(yaw) <= 0.25f) {
        command.mode = 2;
        command.gaitType = 1;
        command.velocity[0] = forward;
        command.velocity[1] = lateral;
        command.yawSpeed = yaw;
      }
      if (command.mode != last_requested_mode) {
        last_requested_mode = command.mode;
        std::cerr << "Requesting Go1 mode " << last_requested_mode << ".\n";
      }
      udp.SetSend(command);
      udp.Send();
    }
    std::this_thread::sleep_for(10ms);
  }
}
