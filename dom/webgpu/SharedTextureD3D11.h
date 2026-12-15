/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef GPU_SharedTextureD3D11_H_
#define GPU_SharedTextureD3D11_H_

#include "mozilla/gfx/FileHandleWrapper.h"
#include "mozilla/webgpu/SharedTexture.h"

struct ID3D11Texture2D;
struct ID3D12Resource;

namespace mozilla {

namespace layers {
class FenceD3D11;
}  // namespace layers

namespace webgpu {

class SharedTextureD3D11 final : public SharedTexture {
 public:
  static UniquePtr<SharedTextureD3D11> Create(
      WebGPUParent* aParent, const ffi::WGPUDeviceId aDeviceId,
      const uint32_t aWidth, const uint32_t aHeight,
      const struct ffi::WGPUTextureFormat aFormat,
      const ffi::WGPUTextureUsages aUsage);

  SharedTextureD3D11(
      const uint32_t aWidth, const uint32_t aHeight,
      const struct ffi::WGPUTextureFormat aFormat,
      const ffi::WGPUTextureUsages aUsage,
      const RefPtr<ID3D11Texture2D> aTexture,
      RefPtr<gfx::FileHandleWrapper>&& aSharedHandle,
      const layers::CompositeProcessFencesHolderId aFencesHolderId,
      RefPtr<layers::FenceD3D11>&& aWriteFence);
  virtual ~SharedTextureD3D11();

  void* GetSharedTextureHandle();

  // Makes aQueueId wait, on the GPU, until the compositor and earlier frames
  // are done with the texture, before it is reused.
  bool WaitForPreviousUses(WebGPUParent* aParent, RawId aQueueId);

  ID3D12Resource* GetD3D12Resource() const;
  void SetD3D12Resource(ID3D12Resource* aResource);

  Maybe<layers::SurfaceDescriptor> ToSurfaceDescriptor() override;

  FrontBufferSnapshot GetSnapshot() override;

  SharedTextureD3D11* AsSharedTextureD3D11() override { return this; }

 protected:
  const RefPtr<ID3D11Texture2D> mTexture;
  const RefPtr<gfx::FileHandleWrapper> mSharedHandle;
  const layers::CompositeProcessFencesHolderId mFencesHolderId;
  const RefPtr<layers::FenceD3D11> mWriteFence;
  // mTexture as opened by wgpu's D3D12 device. Kept so that a recycled texture
  // is opened only once, since opening it can block.
  RefPtr<ID3D12Resource> mD3D12Resource;
};

}  // namespace webgpu
}  // namespace mozilla

#endif  // GPU_Texture_H_
