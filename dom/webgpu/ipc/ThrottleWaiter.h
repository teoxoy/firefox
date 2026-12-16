/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef GPU_ThrottleWaiter_H_
#define GPU_ThrottleWaiter_H_

#include "mozilla/UniquePtr.h"
#include "mozilla/ipc/SharedMemoryMapping.h"

namespace mozilla {
class CrossProcessSemaphore;
namespace webgpu {
namespace ffi {
struct WGPUThrottleHeader;
}  // namespace ffi

// The content-process side of a queue's submit throttle or a canvas's frame
// throttle. Empty if the GPU process doesn't pace them. See
// WebGPUChild::WaitForThrottle().
struct ThrottleWaiter {
  ipc::SharedMemoryMapping mMapping;
  const ffi::WGPUThrottleHeader* mHeader = nullptr;
  UniquePtr<CrossProcessSemaphore> mWakeup;
};

}  // namespace webgpu
}  // namespace mozilla

#endif  // GPU_ThrottleWaiter_H_
