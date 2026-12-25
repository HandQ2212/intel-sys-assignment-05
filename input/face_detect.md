🤖 **Applying knowledge of `@mobile-developer`...**
📚 **Using skills: `@clean-code` + `@mobile-design`...**

---

Dưới đây là phần trình bày chi tiết từ đầu về toàn bộ cơ chế **Detect mặt**, **Kéo dãn Filter theo cử động cơ mặt**, và **Bí quyết làm sao để hở được miệng thật** trong phần source code mới của tính năng AR Face Filter tại local.

---

### TỔNG QUAN KIẾN TRÚC

Hệ thống hoạt động nhờ sự kết hợp nhịp nhàng giữa 3 thành phần cốt lõi:
1. **Google ML Kit Face Mesh**: AI phát hiện và bám sát **468 điểm mốc 3D** trên khuôn mặt theo từng khung hình camera.
2. **Google Filament 3D Engine**: Dựng mô hình lưới tam giác 3D (3D Mesh) và kéo dãn texture mặt nạ (Bulldog, khỉ, mèo...) theo các điểm landmark.
3. **OpenGL ES Custom Shader Pipeline**: Đảm nhận việc hòa trộn tầng màu (Compositing) giữa ảnh camera người thật và mặt nạ 3D thông qua kênh Alpha.

```
[ Camera Frame ] 
      │
      ├───► [ ML Kit Face Mesh ] ──► Trích xuất 468 điểm 3D (x, y, z)
      │                                       │
      │                                       ▼
      │                             [ CoordinateTransformer ] ──► Chuẩn hóa góc quay & lật gương
      │                                       │
      │                                       ▼
      │                            [ Filament 3D Engine ]
      │                            - Cập nhật 468 đỉnh (Vertices)
      │                            - Gán UV Texture (Chó, Mèo, Troll...)
      │                            - Khoét lỗ miệng bằng Index Buffer
      │                                       │
      │                                       ▼ (Render ra Face Texture có Alpha)
      ▼                                       │
[ Camera OES Texture ] ───────────────────────┤
                                              ▼
                                    [ CompositeShader ]
                        - Vùng có mặt nạ (Alpha > 0) ──► Vẽ da/lông filter
                        - Vùng khoét miệng (Alpha = 0) ──► Lộ 100% camera miệng thật!
```

---

### 1. Cơ chế Detect khuôn mặt (Face Landmark Detection)

Xử lý chính tại file [`FaceMeshAnalyzer.kt`](file:///Users/handq2212/XGame/Android_Capybara/app/src/main/java/com/example/baseproject/presentation/screen/facefilter/engine/FaceMeshAnalyzer.kt) và [`CoordinateTransformer.kt`](file:///Users/handq2212/XGame/Android_Capybara/app/src/main/java/com/example/baseproject/presentation/screen/facefilter/engine/CoordinateTransformer.kt):

- **Trích xuất 468 điểm 3D thời gian thực**: Mỗi frame từ CameraX được gửi tới `FaceMeshDetector` của Google ML Kit với chế độ `FaceMeshDetectorOptions.FACE_MESH`. Bộ nhận diện này trả về đúng **468 điểm mốc không gian 3D** (`PointF3D`: $x, y, z$). Các điểm này bao phủ chi tiết từng bộ phận: sống mũi, khóe mắt, trán, gò má, cằm và **đặc biệt là toàn bộ viền môi trên (upper lip) và viền môi dưới (lower lip)**.
- **Biến đổi hệ tọa độ (`CoordinateTransformer.kt`)**: Tọa độ pixel từ camera không thể đưa thẳng vào đồ họa 3D mà phải qua ma trận biến đổi:
  - Bù trừ góc xoay của thiết bị (`rotationDegrees`).
  - Lật đối xứng trục X (`mirroring`) nếu dùng camera trước để chuyển động khớp như soi gương.
  - Chuẩn hóa về không gian tọa độ Normalized Orthographic $(x \in [-1, 1], y \in [-1, 1], z)$ để khớp hoàn toàn với góc nhìn của 3D Camera trong Filament.

---

### 2. Cơ chế "Kéo dãn" Filter theo cơ mặt (Mesh Deformation & UV Mapping)

Xử lý tại [`FilamentFaceRenderer.kt`](file:///Users/handq2212/XGame/Android_Capybara/app/src/main/java/com/example/baseproject/presentation/screen/facefilter/engine/FilamentFaceRenderer.kt):

Filter ở đây **không phải là ảnh dán 2D tĩnh**, mà là một **mặt nạ đa giác 3D (3D Mesh)** được bọc da:

1. **Vertex Buffer (468 đỉnh)**: Filament khởi tạo một khối hình học gồm 468 đỉnh. Mỗi đỉnh lưu 5 thông số `(x, y, z, u, v)`:
   - $(x, y, z)$: Tọa độ không gian 3D lấy từ kết quả nhận diện ML Kit.
   - $(u, v)$: Tọa độ tương ứng trên bức ảnh 2D texture của filter (mặt chó Bulldog, khỉ, mèo...).
2. **UV Mapping chuẩn (`mesh/uv_map.bin`)**: Tọa độ $(u, v)$ của 468 đỉnh được định nghĩa cố định trong file nhị phân `uv_map.bin`. Nó quy định vị trí: đỉnh nào sẽ gắn với chóp mũi chó, đỉnh nào gắn với viền tai, đỉnh nào gắn với khóe mép.
3. **Kéo dãn tự nhiên (Deformation)**: Ở mỗi khung hình, khi khuôn mặt người dùng chuyển động, hàm `updateVertices()` sẽ cập nhật tọa độ $(x, y, z)$ của các đỉnh:
   - Khi quay mặt sang trái/phải, các đỉnh di chuyển theo chiều sâu $Z$ và trục $X$, tạo độ khối 3D.
   - Khi nhăn mặt, phồng má hay cười, các đỉnh dãn ra kéo theo các mảng tam giác dãn ra, khiến lớp lông/da thú biến dạng mềm mại bám sát theo biểu cảm thật.

---

### 3. Bí quyết: Làm sao để "Hở được miệng" lộ răng & khoang miệng thật?

Đây là phần xử lý thông minh nhất, được tạo thành bởi **3 yếu tố kỹ thuật đồng bộ**:

#### Yếu tố 1: Topology lưới 3D có "lỗ khoét rỗng" (Index Buffer Hole)
Một mô hình 3D được ghép lại từ các mặt tam giác thông qua danh sách chỉ số đỉnh (`IndexBuffer`), được tải từ các file binary trong thư mục `assets/mesh/` thông qua [`FaceMeshConstants.kt`](file:///Users/handq2212/XGame/Android_Capybara/app/src/main/java/com/example/baseproject/presentation/screen/facefilter/engine/FaceMeshConstants.kt):

- Trong file `indices_stable_eye_mouth.bin` (dùng cho Bulldog, Chihuahua, Mèo, Heo, Face 1, 2, 4...):
  - Chỉ có **356 đỉnh** được dùng để vẽ các tam giác (bỏ qua các đỉnh lòng trong môi và con ngươi).
  - Toàn bộ **20 điểm thuộc lòng trong môi (`inner lips`) hoàn toàn bị loại bỏ (0/20)**.
  - **Không có bất kỳ tam giác nào nối giữa môi trên và môi dưới (0 bridging triangles)**.
  - Điều này có nghĩa là: Ngay từ cấu trúc hình học ban đầu, vùng khoảng trống giữa hai bờ môi đã là một **"lỗ thủng" hình học** không có bất kỳ tam giác nào che chắn!

#### Yếu tố 2: Tách rời bờ môi theo khẩu hình người thật
- **Khi người dùng ngậm miệng**: Các điểm landmark của môi trên và môi dưới nằm sát khít vào nhau, tạo cảm giác như mặt nạ đang liền kín.
- **Khi người dùng há miệng**: ML Kit lập tức phát hiện các điểm ở môi dưới di chuyển xuống theo cằm, còn các điểm ở môi trên giữ nguyên hoặc nhếch lên.
- Vì không có tam giác nào kết nối giữa 2 bờ môi, **lưới 3D tự động tách đôi ra** theo đường ranh giới đó. Miệng người dùng há to bao nhiêu thì "lỗ khoét" trên mặt nạ 3D mở rộng bấy nhiêu!

#### Yếu tố 3: Hòa trộn bằng Kênh Alpha tại Composite Shader
Sau khi Filament render mặt nạ 3D lên một Texture FBO riêng (`faceMeshCameraSpaceTexId`):

- Toàn bộ những vùng **không có tam giác 3D** (bao gồm: lỗ khoét miệng, hốc mắt, và vùng không gian bên ngoài khuôn mặt) sẽ có giá trị **Alpha = 0** (`GLES20.glClearColor(0, 0, 0, 0)`).
- Tại tầng cuối cùng trong [`CompositeShader.kt`](file:///Users/handq2212/XGame/Android_Capybara/app/src/main/java/com/example/baseproject/presentation/screen/facefilter/engine/shader/CompositeShader.kt):
  ```glsl
  void main() {
      vec4 baseColor = texture2D(inputImageTexture, fragCoord); // Ảnh Camera người thật
      vec4 blurColor = texture2D(blurImageTexture, fragCoord);  // Ảnh Camera làm mờ nhẹ viền
      vec4 faceColor = texture2D(faceImageTexture, fragCoord);  // Mặt nạ 3D Filament vừa vẽ

      // NẾU TẠI ĐÓ MẶT NẠ KHÔNG CÓ HÌNH (Alpha = 0, tức lỗ khoét miệng & mắt)
      if (faceColor.a <= 0.001) {
          gl_FragColor = baseColor; // Giữ nguyên 100% hình ảnh Camera thật!
          return;
      }

      // Nếu có mặt nạ (Alpha > 0): Hòa trộn màu filter với camera & blur viền
      vec3 unmultipliedFace = faceColor.rgb / max(faceColor.a, 0.0001);
      vec3 mixBlurColor = mix(blurColor.rgb, unmultipliedFace, faceColor.a * faceColor.a * 0.6);
      vec4 finalMix = vec4(mixBlurColor, faceColor.a);
      vec4 finalColor = mix(baseColor, finalMix, faceColor.a);

      gl_FragColor = vec4(finalColor.rgb, 1.0);
  }
  ```

👉 **Kết quả:** Ngay tại vị trí lỗ khoét của miệng, shader nhận thấy `faceColor.a <= 0.001` nên nó vẽ thẳng pixel của `baseColor` (camera thật). Nhờ đó, người dùng nhìn thấy toàn bộ **răng thật, lưỡi thật và bên trong khoang miệng thật** chuyển động một cách tự nhiên bên trong lớp mặt nạ 3D!

---

### 4. Các chế độ khoét trong `face_filters_data.json`

Hệ thống hỗ trợ linh hoạt 3 kiểu topology thông qua trường `faceType`:
- **`stable_eye_mouth`** *(Bulldog, Chihuahua, Funny Cat, Funny Pig, Face 1, 2, 4, 5, 6, 7, 8)*: Khoét rỗng cả 2 mắt và miệng $\rightarrow$ Người dùng cử động chớp mắt thật và há miệng thật.
- **`stable_mouth`** *(Face Filter 3)*: Chỉ khoét miệng, còn 2 mắt vẫn giữ nguyên các tam giác phủ texture mắt troll vẽ sẵn $\rightarrow$ Lộ miệng thật há nhưng mắt là mắt hoạt hình troll.
- **`original_mouth`** *(Monkey filter)*: Giữ đầy đủ viền môi 3D của mặt khỉ nhưng môi trên và môi dưới tách rời, khi há miệng mặt khỉ vẫn mở ngoác theo khẩu hình thật.