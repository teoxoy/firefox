/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef GPU_QueueSubmitWaiter_H_
#define GPU_QueueSubmitWaiter_H_

#include <cstdint>

#include "mozilla/UniquePtr.h"
#include "mozilla/ipc/SharedMemoryMapping.h"

namespace mozilla {
class CrossProcessSemaphore;
namespace webgpu {
namespace ffi {
struct WGPUQueueSubmitThrottleHeader;
}  // namespace ffi

// The content-process side of a queue's submit throttle. Empty if the GPU
// process doesn't throttle the queue.
struct QueueSubmitWaiter {
  ipc::SharedMemoryMapping mMapping;
  const ffi::WGPUQueueSubmitThrottleHeader* mHeader = nullptr;
  UniquePtr<CrossProcessSemaphore> mWakeup;
  uint64_t mSentSubmits = 0;
};

}  // namespace webgpu
}  // namespace mozilla

#endif  // GPU_QueueSubmitWaiter_H_
