# Khảo sát nguyên lý JPEG AI thông qua Learned Image Compression
## Autoencoder, Hyperprior và PCA trên tập ảnh mặt ORL

> **Phạm vi:** báo cáo khảo sát và cài đặt nguyên mẫu học thuật. Bitstream LIC trong
> repository là định dạng thử nghiệm riêng, **không phải** bitstream JPEG AI và không
> tuyên bố tuân thủ ISO/IEC 6048-1:2025. Các kết quả trên ảnh mặt là phép thử nhỏ; không
> thể dùng để kết luận hệ thống đạt chất lượng SOTA.

## Tóm tắt

**Sinh viên thực hiện:** Lê Minh Nhật (22127308), Nguyễn Hồng Phúc (22127333)  
**Giảng viên hướng dẫn:** Lý Quốc Ngọc  
**Đơn vị:** Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên,
Đại học Quốc gia Thành phố Hồ Chí Minh

Đồ án khảo sát bài toán nén ảnh mất dữ liệu theo hướng end-to-end learned image
compression (LIC), tập trung vào autoencoder và scale hyperprior, đồng thời cài đặt
PCA/eigenface để tạo vector đặc trưng và làm đối chứng tuyến tính trên tập mặt ORL.
Hệ thống nhận ảnh, tạo biểu diễn có lượng tử hóa, mã hóa entropy thành bitstream; bộ
giải mã dùng cùng mô hình/basis để khôi phục ảnh gần đúng. Trong huấn luyện, ảnh đầu
vào đồng thời là ground truth; không cần nhãn lớp cho mục tiêu nén. Nhãn danh tính chỉ
dùng chia tập theo người và tính rank-1.

Repository đã có pipeline huấn luyện, codec thử nghiệm, PCA, các baseline JPEG/WebP/
AVIF, đánh giá chất lượng/ngữ nghĩa và minh chứng kiểm thử. Báo cáo này tổng hợp các
kết quả đã lưu, đồng thời phân biệt rõ bitrate ước lượng với kích thước bitstream thật.
Trên 60 ảnh ORL test, WebP ở quality 1 đạt trung bình 0.264 bpp, 27.95 dB PSNR;
JPEG quality 1 đạt 0.664 bpp, 22.59 dB. LIC λ=0.02 dùng 0.228 bpp nhưng chỉ đạt
13.43 dB; PCA k=20, 4 bit có bitstream mỗi ảnh khoảng 0.154 bpp và 20.06 dB,
chưa tính basis PCA dùng chung. Vì thế, bitrate đơn lẻ không đủ để gọi một codec là
tốt hơn: phải so sánh cùng chất lượng, tính overhead và xem cả độ phức tạp.

**Từ khóa:** JPEG AI, learned image compression, autoencoder, hyperprior, rate–distortion,
PCA, eigenface, ORL.

## Mục lục

1. [Giới thiệu](#chương-1-giới-thiệu)
2. [Các công trình liên quan](#chương-2-các-công-trình-nghiên-cứu-liên-quan)
3. [Phương pháp](#chương-3-phương-pháp)
4. [Cài đặt và thử nghiệm](#chương-4-cài-đặt-và-thử-nghiệm)
5. [Kết luận và hướng phát triển](#chương-5-kết-luận-và-hướng-phát-triển)

---

# Chương 1. Giới thiệu

## 1.1. Bối cảnh chung

Ảnh số ngày càng có độ phân giải và số lượng lớn. Nén ảnh nhằm giảm số bit cần lưu
trữ/truyền tải nhưng vẫn giữ chất lượng phù hợp với người xem hoặc tác vụ máy. JPEG
truyền thống dùng biến đổi, lượng tử hóa và mã entropy được thiết kế thủ công. LIC
thay một phần các khối biến đổi/ước lượng xác suất bằng mạng nơ-ron học từ dữ liệu.
JPEG AI là một tiêu chuẩn mã hóa ảnh dựa trên học máy; tiêu chuẩn có quy định
bitstream, giải mã và nhiều chức năng hệ thống. Một mạng autoencoder đơn lẻ không
đồng nghĩa với một bộ mã hóa JPEG AI tuân thủ chuẩn [1].

Trong phạm vi đồ án, “JPEG AI” là động lực khảo sát. Hệ thống được cài đặt là một
nguyên mẫu LIC nhỏ có hyperprior, cùng nhánh PCA và codec cổ điển làm đối chứng.

## 1.2. Động lực và ý nghĩa

**Ý nghĩa khoa học.** Đồ án minh họa mối liên hệ giữa biến đổi ảnh, lượng tử hóa,
mô hình entropy, bitstream và tối ưu rate–distortion. PCA cung cấp một trường hợp
tuyến tính dễ diễn giải; hyperprior cho thấy mạng có thể học biểu diễn và xác suất
latent cùng lúc.

**Ý nghĩa thực tiễn.** Đo bpp từ byte thực, độ méo ảnh, chất lượng theo metric ngữ
nghĩa và chi phí suy luận giúp tránh kết luận chỉ dựa trên bitrate lý thuyết. Báo cáo
cũng chỉ ra vấn đề overhead khi phải truyền basis PCA và chi phí padding của mạng.

## 1.3. Phát biểu bài toán

### Input, output và mục tiêu

- **Bộ mã hóa:** ảnh số đầu vào \(x\), cùng cấu hình/mô hình cần thiết, sinh file
  bitstream \(b\). Với nén mất dữ liệu, không yêu cầu khôi phục từng pixel chính xác.
- **Bộ giải mã:** bitstream \(b\), mô hình/basis tương ứng và metadata, sinh ảnh tái
  tạo \(\hat{x}\) cùng kích thước/không gian màu với ảnh cần giải mã.
- **Mục tiêu:** giảm số bit của \(b\) trong khi khống chế độ méo \(D(x,\hat{x})\),
  chi phí tính toán và nhu cầu truyền side information.
- **Nén/giải nén không đối xứng tuyệt đối:** bộ giải mã phải có đúng checkpoint/basis
  của encoder. Bitstream nguyên mẫu không tự chứa mô hình và không tương thích với
  decoder JPEG AI.

Với ảnh xám kích thước \(r \times c\), đầu vào có thể xem là ma trận
\(x \in \{0,\ldots,255\}^{r \times c}\), hoặc vector \(x \in \mathbb{R}^{d}\),
\(d=rc\). Với ảnh màu, \(d=rcC\) với \(C\) kênh. Đầu ra sau giải mã là
\(\hat{x}\) trong cùng kích thước, thường được chuẩn hóa về \([0,1]\) trong pipeline.

### Framework chung — chưa chọn giải pháp cụ thể

| Công đoạn | Đầu vào / đầu ra | Ẩn số hoặc quyết định cần tìm |
| --- | --- | --- |
| 1. Chuẩn hóa dữ liệu | Ảnh gốc → tensor/không gian màu/kích thước chuẩn | Màu xám hay RGB, chuẩn hóa, resize/alignment, padding |
| 2. Biểu diễn | Ảnh → mã trung gian | Phép biến đổi \(T\), số chiều/kênh latent, cấu trúc không gian |
| 3. Lượng tử hóa | Mã liên tục → ký hiệu rời rạc | Bộ lượng tử \(Q\), số bit, bước lượng tử và vùng clipping |
| 4. Mô hình xác suất | Ký hiệu và side information → phân bố | \(p(\cdot)\), prior, context, mô hình phụ và cách truyền nó |
| 5. Mã hóa entropy | Ký hiệu + xác suất → bitstream | Mã hóa số học/range, thứ tự ký hiệu, cú pháp và header |
| 6. Giải mã/tái tạo | Bitstream → ký hiệu → ảnh | Quy tắc giải mã, side information, phép biến đổi nghịch |
| 7. Tối ưu và đánh giá | Dữ liệu học/kiểm thử → mô hình/báo cáo | Hàm méo, trọng số rate–distortion, metric, độ phức tạp |

Framework này cho phép so sánh các giải pháp theo cùng công đoạn thay vì gắn chặt
phát biểu bài toán với một kiến trúc mạng cụ thể.

## 1.4. Đóng góp và câu hỏi nghiên cứu

1. Trình bày bài toán nén ảnh theo framework tổng quát, sau đó ánh xạ PCA và
   autoencoder–hyperprior vào từng công đoạn.
2. Cài đặt PCA/eigenface tạo vector đặc trưng cho từng ảnh mặt, lượng tử hệ số và
   tái tạo ảnh.
3. Huấn luyện/đánh giá LIC MSE trên ORL, mã hóa bitstream thử nghiệm, đo actual bpp,
   estimated bpp, PSNR, MS-SSIM, cosine, rank-1 và MACs.
4. Đánh giá JPEG, WebP, AVIF trên cùng 60 ảnh ORL; lưu ý sự khác nhau về chi phí
   mô hình/basis và độ méo.
5. Ghi nhận rõ hạn chế: thí nghiệm LIC nhỏ, chất lượng thấp, không có kiểm thử tuân
   thủ JPEG AI và không có tập dữ liệu tự nhiên đủ lớn để chứng minh cạnh tranh SOTA.

**Câu hỏi chính:** (i) mỗi giải pháp thay đổi công đoạn nào và trade-off ra sao;
(ii) trong thí nghiệm hiện có, phương pháp nào đạt bitrate/chất lượng/chi phí tốt hơn
trên đúng giao thức đã đo? Báo cáo không suy rộng kết quả ORL thành kết luận cho mọi
loại ảnh.

---

# Chương 2. Các công trình nghiên cứu liên quan

## 2.1. Tiến triển phương pháp

1. **PCA/eigenface.** PCA biểu diễn ảnh bằng tổ hợp tuyến tính của các thành phần
   chính. Turk và Pentland dùng eigenfaces cho nhận dạng mặt [2]. PCA hữu ích làm
   baseline dễ diễn giải, nhưng basis phải học từ tập đại diện và có thể tốn nhiều
   byte hơn payload khi số ảnh dùng basis ít.
2. **JPEG.** JPEG truyền thống kết hợp biến đổi DCT theo khối, lượng tử hệ số và
   mã entropy [3]. Giải pháp chuẩn hóa, triển khai rộng, nhưng không học biểu diễn
   end-to-end từ tập ảnh.
3. **Scale hyperprior (Ballé và cộng sự, ICLR 2018).** Autoencoder học biến đổi ảnh
   và một hyperprior để mô hình hóa phụ thuộc không gian của latent; prior được học
   đồng thời với autoencoder [4]. Đây là công trình nền tảng được khảo sát trong đồ
   án.
4. **Prior tự hồi quy kết hợp phân cấp (Minnen và cộng sự, NeurIPS 2018).** Thêm
   context tự hồi quy cho latent bên cạnh hyperprior, cải thiện mô hình entropy;
   chi phí giải mã tăng do phụ thuộc tuần tự [5].
5. **Gaussian mixture và attention (Cheng và cộng sự, CVPR 2020).** Dùng likelihood
   hỗn hợp Gaussian rời rạc và module attention nhằm mô hình hóa phân bố latent tốt
   hơn [6].
6. **ELIC (He và cộng sự, CVPR 2022).** Khảo sát chia nhóm kênh không đồng đều và
   context không gian-kênh để cải thiện cân bằng hiệu suất nén/tốc độ, đồng thời
   hỗ trợ preview/progressive decoding [7].
7. **JPEG AI (ISO/IEC 6048 | ITU-T T.840).** Phiên bản 1 được công bố năm 2025;
   tiêu chuẩn hóa codestream và giải mã cùng các chức năng như nhiều mức giải mã,
   tile, progressive, ROI và hỗ trợ ảnh HDR [1]. Các chi tiết chuẩn không được triển
   khai trong repository này.

## 2.2. So sánh theo cùng công đoạn

| Giải pháp | Biểu diễn/biến đổi | Lượng tử & mục tiêu | Mô hình entropy / side info | Mã hóa và giải mã | Ưu điểm / hạn chế chính |
| --- | --- | --- | --- | --- | --- |
| PCA/eigenface [2] | Chiếu vector ảnh lên basis tuyến tính \(U_k\) | Lượng tử từng hệ số; có thể tối ưu lỗi bình phương | Prior hệ số đơn giản hoặc coder cho hệ số; basis/mean là side info dùng chung | Encoder chiếu rồi mã hệ số; decoder nhân basis để tái tạo | Dễ hiểu, có vector đặc trưng; hiệu quả phụ thuộc dữ liệu và overhead basis |
| JPEG [3] | DCT theo block | Lượng tử theo bảng; chất lượng điều khiển bởi quality | Run-length/Huffman theo cú pháp chuẩn | Bitstream và decoder chuẩn hóa | Hệ sinh thái rộng, giải mã nhẹ; không học đặc trưng từ data |
| Scale hyperprior [4] | Autoencoder \(g_a,g_s\); latent \(y\), hyper-latent \(z\) | Lượng tử latent; loss \(R+\lambda D\) | \(p(z)\) factorized và \(p(y\mid z)\) Gaussian có scale | Coder entropy theo xác suất dự đoán | Rate/distortion học end-to-end; cần học dữ liệu/checkpoint và xử lý entropy |
| Joint autoregressive + hyperprior [5] | Autoencoder + context latent | Tối ưu R-D | Hyperprior cộng context tự hồi quy | Giải mã context tuần tự | Entropy model mạnh; giảm khả năng song song/tăng latency |
| Gaussian mixture + attention [6] | Autoencoder, attention | Tối ưu R-D | Likelihood mixture linh hoạt | Coder entropy dùng xác suất đã học | Biểu diễn phân bố tốt; kiến trúc phức tạp hơn |
| ELIC [7] | Transform và latent chia nhóm | Tối ưu R-D | Context theo nhóm/kênh và không gian | Có cơ chế hỗ trợ preview/progressive | Cân bằng tốc độ/chất lượng tốt hơn các cấu hình context nặng; cần mô hình lớn và code chuẩn |
| JPEG AI [1] | Pipeline learned coding được chuẩn hóa | Theo công cụ/điểm hoạt động chuẩn | Quy tắc bitstream/decoder chuẩn tắc | Interoperable codestream | Hướng tới tương thích và chức năng chuẩn; không thể thay bằng một checkpoint tự huấn luyện |

Các kết quả SOTA trong bài báo gốc được đo theo tập dữ liệu, metric, cấu hình và
phần cứng riêng. Không đặt các con số công bố đó vào cùng bảng số thực nghiệm ORL
như thể chúng là phép đo trực tiếp. So sánh định lượng của đồ án ở Chương 4 dùng
cùng ảnh ORL và giao thức thực nghiệm của repository.

## 2.3. Khoảng trống và nội dung đồ án chọn làm

- Bài báo LIC thường tối ưu metric pixel/perceptual nhưng không mặc nhiên tối ưu
  nhận dạng; đồ án đo thêm cosine/rank-1 để minh họa khoảng cách này.
- Rate ước lượng từ likelihood không bằng kích thước bitstream thật; cần báo cáo
  tách biệt và tính header/side information.
- PCA có thể báo bpp hệ số rất nhỏ nếu không tính basis; đồ án có thêm kích thước
  basis và phân tích khấu hao theo số ảnh.
- Đồ án chọn **tái hiện nguyên lý và phép đo**, không đề xuất kiến trúc mới hoặc
  khẳng định vượt codec hiện đại. Các thiếu hụt chính cần giải quyết tiếp là dữ liệu
  train đa dạng, benchmark LIC–SOTA công bằng và kiểm tra conformance.

---

# Chương 3. Phương pháp

## 3.1. Hai nhánh được cài đặt

### Nhánh PCA/eigenface

Với \(m\) ảnh train, vector hóa ảnh thứ \(i\) thành \(x_i\in\mathbb{R}^{d}\). Tính
trung bình \(\mu\), ma trận dữ liệu đã trừ trung bình
\(X=[x_1-\mu,\ldots,x_m-\mu]^T\), rồi tìm các eigenvector ứng với \(k\) eigenvalue
lớn nhất của covariance (cài đặt dùng ma trận Gram \(m\times m\) khi \(m\ll d\)).
Gọi các eigenvector hàng là \(U_k\), đặc trưng của ảnh:

\[
f_i=U_k(x_i-\mu), \qquad \hat{x}_i=\mu+U_k^T f_i.
\]

Trong mã, mỗi hàng của `components` là một principal component và
`transform()` trả về vector \((m,k)\). Lượng tử hệ số dùng số bit \(b_j\), bước
\(\Delta_j=6\sqrt{\lambda_j}/2^{b_j}\) (xấp xỉ phủ \(\pm3\sigma_j\)); ảnh tái tạo
được cắt về miền hợp lệ. Nguồn cài đặt: `src/pca_features.py`, `src/pca_sweep.py`,
`src/pca_codec.py`.

PCA là phép phân tích thống kê tuyến tính fit trên ảnh train; **không phải mạng
deep learning**. Nhãn danh tính không tham gia fit basis. Split theo danh tính giúp
tránh ảnh cùng một người xuất hiện ở cả train và test.

### Nhánh autoencoder–scale hyperprior

1. Analysis transform \(g_a\) mã hóa ảnh thành latent \(y=g_a(x)\).
2. Hyper-analysis \(h_a\) tạo side latent \(z=h_a(y)\).
3. Lượng tử \(z\) thành \(\hat{z}\); hyper-synthesis \(h_s(\hat{z})\) dự đoán scale
   Gaussian của \(y\) (biến thể mean-scale còn dự đoán mean).
4. Lượng tử \(y\) thành \(\hat{y}\). Likelihood của \(z\) được mô hình bằng prior
   factorized; likelihood của \(y\) là Gaussian trên từng bin lượng tử, điều kiện
   theo hyperprior.
5. Synthesis transform \(g_s(\hat{y})\) sinh \(\hat{x}\).
6. Khi mã hóa, coder thử nghiệm mã \(z\) rồi \(y\) thành byte stream; giải mã cần
   cùng kiến trúc và checkpoint. Các bước này được hiện thực trong `src/models.py`
   và `src/codec.py`.

### Công đoạn nào sử dụng AI?

- **Có học máy:** \(g_a,g_s,h_a,h_s\), tham số prior/entropy model và các tham số
  mạng được cập nhật bằng gradient descent trên dữ liệu train.
- **Không phải học có giám sát phân lớp:** mục tiêu nén nhận ảnh \(x\) làm đầu vào
  và chính \(x\) làm target tái tạo; không cần nhãn class/danh tính.
- **Không phải phần mạng:** đọc/ghi ảnh, padding, lượng tử chính xác lúc inference,
  coder range, tính PSNR/MS-SSIM và tạo bảng kết quả.
- **PCA:** học mean/basis bằng phân rã trị riêng từ dữ liệu, nhưng không dùng mạng
  nơ-ron hay nhãn người.
- **Rank-1:** chỉ dùng label tên thư mục ORL ở bước đánh giá ngữ nghĩa.

## 3.2. Huấn luyện và ground truth

Mỗi batch gồm patch ảnh \(x\in[0,1]^{B\times3\times H\times W}\). Ground truth là
chính patch ảnh trước khi mã hóa: \(x_{\mathrm{gt}}=x\). Với ảnh mặt xám, loader
chuyển sang RGB bằng cách lặp kênh; metric PCA/nhận dạng đọc ảnh xám.

Trong huấn luyện, lượng tử hóa được xấp xỉ bằng nhiễu đều \(U(-0.5,0.5)\) để gradient
có thể lan truyền. Ở inference dùng làm tròn số nguyên. Mô hình tối ưu:

\[
L = R + \lambda D,\qquad
R = \frac{1}{BHW}\sum_{v\in\{y,z\}}\sum -\log_2 p_v(\hat v).
\]

Với `mse`, \(D=\mathrm{MSE}(x,\hat{x})\). Với `msssim`,
\(D=1-\mathrm{MS\text{-}SSIM}(x,\hat{x})\). \(\lambda\) cân bằng số bit ước lượng
và méo; thay đổi \(\lambda\) thường tạo điểm khác nhau trên đường rate–distortion.
Loss này được tối ưu khi học, còn đánh giá báo cáo cả bpp thật và metric ảnh. Rate
ước lượng là proxy cho số bit; chỉ bpp từ byte stream mới tính overhead của coder/
header trong định dạng đã cài.

## 3.3. Tiến trình hoạt động

**Huấn luyện**

```text
Ảnh train ──> chuẩn hóa + chia train/validation theo seed
    └─> lấy patch ──> g_a -> y ──> h_a -> z
                      └─> lượng tử xấp xỉ y,z; h_s dự đoán p(y|z)
                      └─> g_s -> x_hat
    └─> so sánh x_hat với ground truth x, tính R + lambda*D
    └─> lan truyền ngược, cập nhật tham số; chọn checkpoint trên validation
```

**Kiểm thử/nén**

```text
Ảnh test -> padding nếu cần -> encoder + lượng tử nguyên
         -> entropy coder -> bitstream (z, y, header)
Bitstream + đúng checkpoint -> entropy decoder -> z_hat, y_hat
         -> g_s -> crop phần padding -> ảnh tái tạo x_hat
```

Validation không dùng Kodak trong các cấu hình dự án; test danh tính ORL được giữ
riêng. Khi so codec cổ điển, cùng ảnh test được mã/giải mã rồi tính metric trên ảnh
đầu ra.

## 3.4. Độ đo hiệu suất và độ phức tạp

- **Bitrate:** \(\mathrm{bpp}=\frac{8\times\text{số byte bitstream}}{r c}\).
  Original-size pixels là mẫu số chính; `pad_overhead.csv` cũng báo thêm bpp nếu
  chia theo số pixel sau padding. `estimated_bpp` từ likelihood được ghi tách.
- **Tỷ lệ nén:** với ảnh xám ORL 8 bit/pixel chưa nén, tỷ số tham khảo là
  \(8/\mathrm{bpp}\). Tỷ số này không tính container ngoài ảnh nguồn và không thay
  thế phép so ở cùng chất lượng.
- **PSNR:** \(10\log_{10}(MAX^2/\mathrm{MSE})\), \(MAX=1\). Cao hơn thường đồng nghĩa
  sai số bình phương pixel thấp hơn.
- **MS-SSIM:** độ tương đồng cấu trúc đa tỉ lệ; cao hơn thường tốt hơn theo cấu trúc
  thị giác.
- **Mean cosine:** cosine giữa đặc trưng PCA của ảnh gốc và ảnh giải mã.
- **Rank-1:** tỷ lệ ảnh query có ảnh gần nhất mang đúng identity trong gallery theo
  giao thức trong `src/semantic_eval.py`. Không thay thế đánh giá nhận dạng trên
  benchmark lớn.
- **Thời gian và độ phức tạp:** thời gian encode/decode trung bình trên ảnh; số tham
  số và MACs cho một ảnh 128×128. Thời gian phụ thuộc CPU/GPU, phiên bản thư viện,
  warm-up và luồng chạy; chỉ MACs/tham số ít phụ thuộc môi trường hơn.
- **BD-rate:** chỉ có ý nghĩa khi hai đường R-D chồng lấp đủ miền chất lượng và cùng
  nguồn bitrate. Bảng hiện tại ghi “do not overlap” khi không đủ miền chung; không
  ngoại suy thành kết quả số.

---

# Chương 4. Cài đặt và thử nghiệm

## 4.1. Dữ liệu, nhãn và giao thức

### ORL (Olivetti Research Laboratory)

`data/faces/` (không được Git phân phối; cần tải/cung cấp dữ liệu theo hướng dẫn trong
`data/faces/README`) có 400 ảnh, 40 danh tính, 10 ảnh/người, grayscale 92×112 (ma trận
NumPy được đọc theo thứ tự \(112\times92\)); ảnh biến thiên nhẹ về ánh sáng, biểu cảm,
nhắm/mở mắt và có/không kính. Nền tối đồng nhất, tư thế nhìn chính diện. Đây là tập
nhỏ, không bao quát pose, nền, độ phân giải hay đa dạng ngoài thực tế. File
`data/faces/README` ghi nguồn và trích dẫn dataset.

Split cố định seed 42 theo **danh tính**:

| Identity split | Danh tính | Số ảnh | Công dụng |
| --- | ---: | ---: | --- |
| Train identities | 28 | 280 | Fit basis PCA; nguồn ảnh train LIC |
| Held-out validation identities | 6 | 60 | Tách khỏi fit/test; không dùng làm validation checkpoint trong kết quả này |
| Held-out test identities | 6 | 60 | Đánh giá PCA, LIC và baseline codec |

Split identity dùng seed 42, được lưu trong output cục bộ và manifest tại
`test_evidence/stage_m4/manifest_faces.json`. Khi học LIC, 280 ảnh từ 28 identity train
được chia ngẫu nhiên theo ảnh thành 238 ảnh train và 42 validation (val fraction
0.15, seed 42); **không ảnh nào từ 6 identity test được đưa vào**. Patch train 64×64,
2 patch/ảnh, batch 4, 12 epoch, model scale hyperprior 16/16/8 kênh.

Ground truth nén là pixel ảnh gốc, không cần annotation thủ công. Tên thư mục `sX`
là label chỉ dành cho split theo identity và metric rank-1. Với n=60 test images,
phép rank-1 dùng ảnh test gốc và ảnh giải mã theo cách được cài đặt; ORL dễ đến mức
rank-1 bão hòa ở nhiều codec nên không chứng minh khả năng tổng quát.

### Kodak

`data/kodak/` chứa 24 ảnh Kodak dùng trong một phép đo JPEG baseline ở giai đoạn
trước. Kết quả LIC pilot 24 ảnh nằm trong `test_evidence/outputs/rd_evaluation/`
và được mô tả trong `test_evidence/test_report.md`; đó là pilot một epoch trên một
dataset train nhỏ, không phải thí nghiệm SOTA. Các thí nghiệm ORL ở M4/M5 không chạy
LIC trên Kodak. Không trộn hai giao thức này thành một bảng cùng tập test.

### Thí nghiệm ảnh tự nhiên DIV2K → Kodak (M6)

Để bổ sung giao thức RGB ngoài ORL, lấy archive train HR chính thức gồm 800 ảnh
DIV2K; manifest tại `test_evidence/stage_m6/div2k_manifest.json` ghi URL, hash
SHA-256 của archive và từng ảnh, cùng điều kiện chỉ dùng cho nghiên cứu học thuật.
Không đưa ảnh gốc vào Git. Thí nghiệm giới hạn ở 256 ảnh đầu theo thứ tự tên file:
205 train và 51 validation, seed 42, chia disjoint theo ảnh; checkpoint được chọn
trên validation. Cấu hình là scale hyperprior 16/16/8, patch 128×128, một patch/ảnh,
batch 4, 5 epoch, MSE với \(\lambda=0.02\). Ảnh Kodak 24 tấm chỉ dùng kiểm thử; không
tham gia gradient hay chọn epoch/checkpoint trong từng lượt. Trên cùng Kodak, đo
actual bitstream LIC và JPEG/WebP/AVIF ở quality 10–90 bước 10; báo cáo PSNR,
MS-SSIM và actual bpp từ byte file.
Sau khi quan sát PSNR thấp của pilot \(\lambda=0.02\) trên Kodak, một lượt
exploratory \(\lambda=0.2\) được chạy; việc dùng Kodak phản hồi vòng phát triển này
khiến M6 không còn là đánh giá mù độc lập. Báo cáo giữ rõ giao thức này và không
dùng để khẳng định tổng quát hóa/SOTA.

### Kết quả ảnh tự nhiên trên Kodak

| Codec/cấu hình | Actual bpp | Estimated bpp | PSNR (dB) | MS-SSIM |
| --- | ---: | ---: | ---: | ---: |
| LIC \(\lambda=0.02\), 5 epoch | 0.01504 | 0.00915 | 13.52 | 0.3749 |
| LIC \(\lambda=0.2\), 10 epoch | 0.01211 | 0.00622 | 13.53 | 0.3760 |
| AVIF q10 | 0.10467 | — | 26.78 | 0.9045 |
| WebP q10 | 0.29634 | — | 29.15 | 0.9396 |
| JPEG q10 | 0.32659 | — | 26.67 | 0.8942 |

Các codec cổ điển được đo từ q10 đến q90; bảng nêu q10 làm điểm bitrate thấp nhất
trong sweep. LIC nằm ngoài miền bitrate đã quét của ba baseline: dùng ít bit hơn
nhưng chất lượng cũng thấp hơn đáng kể. Vì không có miền rate chung, không tính
BD-rate hay tuyên bố so sánh matched-rate. Tăng \(\lambda\) trong lượt exploratory
không tạo cải thiện hữu ích sau 10 epoch; PSNR chỉ tăng khoảng 0.01 dB so với pilot
5 epoch, trong khi actual bpp vẫn khoảng 0.012. Trên tập Kodak, actual bpp LIC cao
hơn estimated khoảng 1.64× (\(\lambda=0.02\)) và 1.95× (\(\lambda=0.2\)), nhỏ hơn
khoảng cách quan sát ở thí nghiệm ORL nhưng vẫn đáng báo cáo.

Độ phức tạp của model là 52,443 tham số; trọng số FP32 0.200 MiB, file checkpoint
0.633 MiB, 0.0136 GMAC encode và 0.0387 GMAC decode cho ảnh 128×128. Thời gian
encode/decode trung bình trên ảnh Kodak là khoảng 54.7/33.0 ms ở pilot \(\lambda=0.02\)
và 279.2/81.8 ms ở lượt \(\lambda=0.2\). Hai phép đo không có warm-up/kiểm soát tải
CPU nên không dùng để kết luận độ trễ của \(\lambda\) nào tốt hơn.

| Thí nghiệm | PSNR validation tốt nhất | Epoch đạt tốt nhất | Ghi chú |
| --- | ---: | ---: | --- |
| \(\lambda=0.02\), 5 epoch | 11.2679 dB | 5 | Cấu hình pilot |
| \(\lambda=0.2\), 10 epoch | 11.2667 dB | 10 | Chạy exploratory sau khi xem Kodak |

CSV từng ảnh, trung bình theo cấu hình, biểu đồ và log huấn luyện được lưu trong
`test_evidence/stage_m6/`; ảnh DIV2K vẫn ở dữ liệu cục bộ ngoài Git.

![Đường cong rate–distortion PSNR trên Kodak](test_evidence/stage_m6/kodak_rd_curve_psnr.png)
![Đường cong rate–distortion MS-SSIM trên Kodak](test_evidence/stage_m6/kodak_rd_curve_ms_ssim.png)

### Chất lượng dữ liệu và tiêu chí xây dựng split

ORL cho phép đánh giá độ nhạy với biểu cảm/ánh sáng nhẹ và kiểm tra rò rỉ danh tính.
Tiêu chí chính là chia người, không chia ngẫu nhiên ảnh của cùng người cho train/test.
Tuy vậy, ORL không có thách thức đủ rộng cho kết luận về ảnh tự nhiên; benchmark mở
rộng cần DIV2K/CLIC để train, Kodak/ảnh chuẩn độc lập để test và nhiều seed/mức chất
lượng. DIV2K và Kodak hiện bổ sung một điểm thực nghiệm nhỏ, chưa thay thế thí nghiệm
nhiều seed, nhiều epoch hay benchmark tổng quát.

## 4.2. Môi trường và hiện thực

- Metadata lần train ghi Python 3.13.14/PyTorch 2.15.0+cpu: CPU, không có CUDA
  (`runs/faces_train/runs/lic_faces_mse/environment.yaml`). Test evidence pilot cũ
  được tạo trong môi trường Python 3.11/PyTorch 2.6; worktree hiện tại đã chạy full
  tests trên Python 3.13.14/PyTorch 2.15.0+cpu.
- Cấu hình face LIC: `configs/faces_lic.yaml`; model 52,443 tham số trong checkpoint
  được phân tích tại `test_evidence/stage_m5/model_stats_verified.json`.
- Độ phức tạp với ảnh padded 128×128: encoder 13,622,528 MAC (0.0136 GMAC), decoder
  38,675,456 MAC (0.0387 GMAC); trọng số FP32 chiếm khoảng 0.200 MiB.
  Training checkpoint của run λ=0.02 là 663,639 byte (0.633 MiB), gồm thêm trạng
  thái optimizer và metadata.
- Ảnh ORL 112×92 được padding lên 128×128. Diện tích được mã tăng 59.01%; do đó
  báo cáo phân biệt bpp theo pixel ảnh gốc (0.2283 với LIC) và bpp theo pixel padded
  (0.1436).
- Codec LIC là range coder thử nghiệm dùng `constriction`; không có kiểm tra bit-exact
  giữa các implement, file format interchange, progressive decode, tile hay ROI của
  JPEG AI.
- Trọng số LIC (~0.200 MiB FP32) và basis PCA phải có ở decoder; kích thước model/
  basis không nằm trong bpp theo ảnh ở bảng codec. Training checkpoint đầy đủ là
  0.633 MiB. Với PCA, overhead basis được báo riêng; với LIC, trọng số phải được
  khấu hao trên số ảnh sử dụng cùng model.
- Baseline JPEG/WebP/AVIF gọi encoder/decoder Pillow trên cùng tập ảnh. Bảng thời
  gian bên dưới là quan sát của lần chạy CPU, không phải benchmark có warm-up/lặp
  kiểm soát.

`configs/base.yaml` là cấu hình RGB tổng quát và yêu cầu dữ liệu train tại
`data/train/`; dữ liệu cục bộ không được Git quản lý. Với ORL, tạo
train-only image folder tái lập bằng
`python -m src.prepare_faces --image-dir data/faces --out-dir runs/faces_train --seed 42`,
sau đó dùng `configs/faces_lic.yaml`. Script không ghi đè thư mục output đã tồn tại.
DIV2K chỉ dùng 256 ảnh trong thí nghiệm M6, không tự nhận đã huấn luyện toàn bộ DIV2K
hay CLIC.

## 4.3. Kết quả nén cùng 60 ảnh mặt test

Các giá trị dưới đây là trung bình từ file đã lưu. Rate của JPEG/WebP/AVIF là byte
file codec thật; LIC là byte bitstream thử nghiệm thật; PCA là byte stream PCA thật
nhưng **chưa** cộng basis dùng chung.

| Phương pháp/cấu hình | Bpp | PSNR (dB) | MS-SSIM | Cosine | Rank-1 | Nguồn rate / chú ý |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| JPEG q1 | 0.6642 | 22.59 | 0.5581 | 0.9704 | 1.000 | byte JPEG |
| WebP q1 | **0.2640** | **27.95** | **0.7956** | 0.9929 | 1.000 | byte WebP |
| AVIF q1 | 0.3370 | 25.86 | 0.7296 | 0.9853 | 1.000 | byte AVIF |
| PCA k=20, b=4 | 0.1536 | 20.06 | — | 0.9929 | 1.000 | bitstream PCA/ảnh, chưa cộng basis |
| LIC \(\lambda=0.02\) | 0.2283 | 13.43 | 0.3236 | -0.0846 | 0.167 | actual bitstream; estimated bpp 0.00647 |
| LIC \(\lambda=0.08\) | 0.2283 | 13.45 | 0.3237 | -0.0846 | 0.167 | actual bitstream; estimated bpp 0.00646 |
| LIC \(\lambda=0.30\) | 0.2283 | 13.76 | 0.3232 | -0.0810 | 0.167 | actual bitstream; estimated bpp 0.00650 |

Nguồn CSV đã lưu trong repository: `test_evidence/stage_m5/codecs.csv`,
`test_evidence/stage_m5/semantic.csv`, `test_evidence/stage_m5/pca_bitstream.csv` và
**CSV đã xác minh nhãn λ** `test_evidence/stage_m5/lic_verified.csv`. File
`test_evidence/stage_m5/lic.csv` là lịch sử trước khi sửa lỗi nhãn λ, nên không dùng
cột lambda của file đó để so sánh. Các tệp trong `runs/` là kết quả cục bộ bị
`.gitignore` loại trừ.

### Diễn giải “cái nào hơn, hơn như thế nào?”

- Trong ba baseline ở quality thấp nhất đã quét, **WebP q1 trội hơn JPEG q1**:
  bitrate 0.2640 thay vì 0.6642 bpp (thấp hơn khoảng 60.3%, hay JPEG dùng khoảng
  2.52 lần số bit), trong khi PSNR cao hơn khoảng 5.36 dB và MS-SSIM cao hơn 0.238.
  Đây là so sánh trong đúng cấu hình Pillow/quality đã dùng, không khẳng định mọi
  encoder/quality khác đều có chênh lệch tương tự.
- **AVIF q1** cũng có bitrate thấp hơn JPEG q1 khoảng 49.3% và chất lượng cao hơn
  khoảng 3.28 dB. AVIF q1 trong lần đo này dùng nhiều bit hơn WebP q1 nhưng PSNR
  thấp hơn; không kết luận chung về codec chỉ từ một quality setting.
- **LIC có bitrate thấp nhưng không tốt hơn về chất lượng**: λ=0.02 dùng ít bit hơn
  WebP q1 khoảng 13.5%, nhưng PSNR thấp hơn khoảng 14.5 dB và rank-1 chỉ 1/6. Ba
  mức λ cho actual bpp gần như giống nhau, cho thấy mô hình/entropy coder hiện tại
  chưa tạo được trade-off hữu ích trên tập test.
- **PCA k=20,b=4** có stream 0.1536 bpp khi chỉ tính payload + header từng ảnh,
  nhưng PSNR thấp hơn WebP q1 khoảng 7.9 dB. Không được gọi PCA là nén tốt hơn nếu
  bỏ qua basis: basis kích thước 865,536 byte (float32) phải được truyền/lưu hoặc
  khấu hao trên nhiều ảnh. Nếu khấu hao trên 60 ảnh, basis thêm khoảng 11.20 bpp.
- Bpp LIC/PCA không bao gồm checkpoint/basis side information. So sánh per-image
  giả định chúng được phân phối trước hoặc chia sẻ trên nhiều ảnh; nếu truyền model
  cho một ảnh, tổng chi phí tăng mạnh.
- Ảnh ORL gốc grayscale có 8 bpp không nén; WebP q1 tương đương khoảng 30.3:1 so
  với raw, JPEG q1 khoảng 12.0:1, LIC khoảng 35.0:1. Đây chỉ là tỷ số so với raw
  8-bit grayscale và không thể thay thế đối chiếu distortion. Với PCA, phải ghi rõ
  có/không tính basis.

Không tính BD-rate giữa các đường không chồng lấp đủ dải PSNR; kết quả tổng hợp
được lưu ở `runs/pca_face/final/bd_rate_table.csv`. Các điểm PCA k≤160 trong sweep
đạt tối đa khoảng 22.41 dB, thấp hơn điểm JPEG q1 khoảng 22.59 dB, nên không có
miền PSNR chung đủ để tính BD-rate theo tiêu chí hiện tại.

![Đường cong rate–distortion PSNR của các cấu hình PCA và JPEG trên ORL](test_evidence/stage_m4/faces/rd_curve_psnr.png)

![Đường cong rate–distortion MS-SSIM của các cấu hình PCA và JPEG trên ORL](test_evidence/stage_m4/faces/rd_curve_ms_ssim.png)

## 4.4. Rate ước lượng so với bitstream thật

Với LIC λ=0.02, likelihood dự đoán trung bình 0.00647 bpp nhưng bitstream thực tế là
0.22826 bpp, lớn hơn xấp xỉ 35 lần. Vì thế không thể tuyên bố mô hình đã đạt 0.0065
bpp trong file lưu. Đây là overhead/độ chưa hiệu quả của coder thử nghiệm và cách
triển khai; khắc phục cần entropy coder/cú pháp thực tế, phân tích overhead theo
latent và kiểm tra đồng bộ phân bố mã hóa-giải mã. Bảng `pad_overhead.csv` cho thấy
padding làm thay đổi mẫu số bpp; số chính trong bảng chất lượng luôn dùng pixel gốc.

PCA k=20,b=4 có khoảng 0.00844 bpp payload và 0.14519 bpp header stream theo phép
đo bitstream. Hai giá trị cộng thành 0.15362 bpp stream, vẫn chưa cộng basis
865,536 byte. Kết quả này giải thích vì sao lý thuyết hệ số \(kb/(rc)\) không phải
là chi phí truyền đầy đủ.

Trọng số LIC khoảng 0.200 MiB (training checkpoint 0.633 MiB) cũng không nằm trong
actual bpp theo ảnh; nếu chỉ truyền trọng số cho một ảnh, tỷ lệ nén toàn hệ thống sẽ
thấp hơn bảng nêu trên. Bảng bpp so sánh luồng ảnh với giả định mô hình đã được phân
phối trước/dùng chung.

## 4.5. Tốc độ và độ phức tạp

| Đoạn mã hóa/giải mã trên ảnh ORL 112×92 | Encode (ms/ảnh) | Decode (ms/ảnh) | Số tham số / MACs |
| --- | ---: | ---: | --- |
| LIC λ=0.02 | 7.86 | 3.98 | 52,443 tham số; 0.0136/0.0387 GMAC cho ảnh 128×128 |
| JPEG q1 | 0.36 | 0.44 | Không đo MACs trong dự án |
| WebP q1 | 4.12 | 0.87 | Không đo MACs trong dự án |
| AVIF q1 | 13.61 | 2.26 | Không đo MACs trong dự án |

Thời gian là trung bình thực nghiệm CPU của các lần chạy được lưu trong
`runs/faces_bench/codecs.csv` và `runs/faces_bench/lic_verified.csv`. Không có
warm-up hay nhiều lần lặp chuẩn hóa; do đó chỉ dùng để nhận xét định tính rằng model
LIC nặng hơn JPEG trong cấu hình này, không dùng làm xếp hạng tốc độ phổ quát.

## 4.6. Kiểm thử phần mềm và tái lập

- Bộ unit/integration trước đó có kết quả lưu trong
  `test_evidence/plan1_code/`; báo cáo test tổng hợp ở `test_evidence/test_report.md`.
- Các test PCA, codec, cấu hình, loss, dữ liệu, model, evaluation, training và report
  nằm trong `tests/`.
- Đánh giá hiện tại được tái lập qua lệnh:

```powershell
python -m src.pca_sweep --image-dir data/faces --out-dir runs/pca_face `
  --k 5 10 20 40 80 160 --bits 2 4 6 8 --export-test-dir runs/pca_face/test_images

python -m src.eval_rd --eval-dir runs/pca_face/test_images --baseline webp `
  --qualities 1 2 3 5 10 20 30 50 70 90 --exp_name webp `
  --out_csv runs/faces_bench/codecs.csv

python -m src.train --config configs/faces_lic.yaml
python -m src.eval_rd --eval-dir runs/pca_face/test_images `
  --checkpoint runs/faces_train/runs/lic_faces_mse/checkpoints/best.pt `
  --codec-mode bitstream --exp_name lic_faces_mse `
  --out_csv runs/faces_bench/lic_verified.csv
```

Lệnh train tạo run/checkpoint mới nếu thư mục run trống; để tái lập đúng các checkpoint
đã báo cáo, dùng đúng config, seed và các checkpoint được lưu, không ghi đè kết quả
đã có. Lệnh đầy đủ cho các baseline nằm trong `README.md` và giao thức ở
`test_evidence/stage_m5/README.md`.

---

# Chương 5. Kết luận và hướng phát triển

## 5.1. Kết luận

Đồ án đã mô tả bài toán nén/giải nén từ framework tổng quát trước khi trình bày PCA
và scale hyperprior; làm rõ ground truth tự tái tạo, hàm loss \(R+\lambda D\), các
nguồn rate, tập train/validation/test và metric. PCA tạo vector đặc trưng k chiều
cho mỗi ảnh mặt, còn LIC học phép biến đổi và mô hình xác suất latent bằng mạng.

Trong thí nghiệm ORL hiện tại, WebP q1 cho trade-off tốt nhất trong các điểm thấp
quality được chọn để trình bày; LIC có rate thấp nhưng ảnh tái tạo/metric ngữ nghĩa
kém; PCA có payload nhỏ nhưng chi phí basis lớn. Kết luận này giới hạn ở đúng 60 ảnh
ORL, cấu hình codec, model nhỏ và phần cứng đã đo. Không có cơ sở để khẳng định
nguyên mẫu vượt JPEG/WebP/AVIF hoặc đạt chuẩn JPEG AI. M6 xác nhận trên Kodak rằng
LIC pilot dùng ít bit nhưng PSNR/MS-SSIM thấp xa các điểm baseline đã quét; tăng
\(\lambda\) trong thử nghiệm ngắn chưa cải thiện rõ rệt.

## 5.2. Hạn chế còn tồn tại

1. 400 ảnh ORL nhỏ, grayscale, nền đơn giản; train chỉ 28 identities. Rank-1 bão hòa
   ở nhiều baseline, nên chưa đủ khả năng phân biệt các codec mạnh.
2. Mạng LIC trên ORL nhỏ, 12 epoch và một seed. Chất lượng thấp cho thấy đây là thí
   nghiệm nguyên lý, không phải bằng chứng SOTA.
3. Estimated bpp lệch xa actual bitstream; coder riêng có overhead đáng kể.
4. PCA bitrate nếu không tính basis gây đánh giá quá lạc quan.
5. M6 chỉ dùng subset 256 ảnh DIV2K, 5/10 epoch và một seed. Kodak được dùng phản hồi
   khi thử \(\lambda=0.2\), nên lượt sau không phải blind test độc lập; không dùng các
   điểm này để tuyên bố tổng quát hóa.
6. Chưa có so sánh lại với checkpoint công bố / CompressAI / JPEG AI Verification
   Model trên cùng data, không có test conformance, progressive, tile, ROI hay HDR.
7. Thời gian đo không phải benchmark chuẩn hóa; cần nhiều lần chạy, warm-up và mô tả
   CPU/GPU chi tiết.
8. DIV2K chỉ dùng mục đích nghiên cứu học thuật theo điều kiện nhà phát hành; không
   phân phối lại ảnh trong repository. M6 dùng 256/800 ảnh, không đại diện cho huấn
   luyện toàn bộ DIV2K.

## 5.3. Hướng phát triển

1. Mở rộng thí nghiệm DIV2K hiện tại tới nhiều ảnh/epoch/seed hoặc CLIC với dữ liệu
   và quyền truy cập phù hợp; ghi manifest/hash và mô tả độ đa dạng.
2. Sweep λ rộng; đánh giá trên Kodak/test chuẩn độc lập cùng JPEG, WebP, AVIF và
   checkpoint LIC mạnh có thể cài đặt.
3. Giảm khoảng cách estimated/actual bpp; tối ưu coder, header, phân bố latent và
   định dạng stream; báo cáo riêng overhead y/z/padding.
4. Thử mean-scale, context/autoregressive hoặc mô hình mixture/attention; đo cả
   distortion và latency, không chỉ bpp.
5. Cải thiện PCA bitstream: lượng tử hóa/entropy-code hệ số, nén basis, khấu hao basis
   trên corpus lớn; báo cáo cả trường hợp basis truyền một lần và truyền mỗi ảnh.
6. Mở rộng đánh giá semantic bằng nhận dạng mặt đã huấn luyện độc lập, nhiều gallery,
   các mức nén và metric ngoài PCA; kiểm soát rò rỉ danh tính.
7. Nếu mục tiêu là JPEG AI, dùng Verification Model/reference software và test suite
   chính thức; cần chứng minh syntax, giải mã chuẩn tắc, interoperability và
   conformance thay vì đổi tên bitstream hiện tại.

## 5.4. Thành viên và phân công công việc

Phân công dưới đây chia cân bằng theo hai nhánh kỹ thuật có độ lớn tương đương:
PCA/eigenface và học nén ảnh bằng autoencoder–hyperprior. Hai thành viên cùng chịu
trách nhiệm xác thực dữ liệu/số liệu, kết luận và trình bày; mỗi người cần rà soát
phần còn lại trước khi nộp.

| Thành viên | Phần việc chính | Sản phẩm chịu trách nhiệm |
| --- | --- | --- |
| Lê Minh Nhật — 22127308 | Khảo sát bài báo/chuẩn và related works; mô tả ORL, split identity và PCA/eigenface; cài đặt, kiểm thử vector đặc trưng, lượng tử và tái tạo PCA; phân tích overhead basis | Chương 1–2 và nhánh PCA trong Chương 3–4; bảng so sánh công trình; số liệu PCA |
| Nguyễn Hồng Phúc — 22127333 | Mô hình autoencoder–hyperprior, loss/ground truth; chuẩn bị và huấn luyện LIC; entropy bitstream, baseline codec và đo độ phức tạp | Nhánh LIC trong Chương 3–4; cấu hình/checkpoint/log; số liệu R-D và complexity |
| Cùng thực hiện | Chốt framework, protocol và split không rò rỉ; đối chiếu số liệu hai nhánh; bàn luận giới hạn, kết luận/hướng phát triển; kiểm thử toàn project và chuẩn bị bảo vệ | Chương 4–5, bản báo cáo cuối, slide và rehearsal |

Đây là phân công theo đầu việc của đồ án, không ghi nhận thay cho nhật ký xác nhận
đóng góp cá nhân. Không đặt mốc hạn nộp theo yêu cầu của nhóm.

## Tài liệu tham khảo

[1] JPEG Committee, “Overview of JPEG AI,” ISO/IEC 6048 | ITU-T T.840; Version 1,
ITU-T T.840.1 / ISO/IEC 6048-1:2025.  
<https://jpeg.org/jpegai/>

[2] M. Turk and A. Pentland, “Eigenfaces for Recognition,” *Journal of Cognitive
Neuroscience*, vol. 3, no. 1, 1991, pp. 71–86. DOI:
<https://doi.org/10.1162/jocn.1991.3.1.71>

[3] ITU-T Recommendation T.81 / ISO/IEC 10918-1, “Digital compression and coding
of continuous-tone still images: Requirements and guidelines.”  
<https://www.itu.int/rec/T-REC-T.81>

[4] J. Ballé, D. Minnen, S. Singh, S. J. Hwang, and N. Johnston, “Variational Image
Compression with a Scale Hyperprior,” *ICLR*, 2018.  
<https://arxiv.org/abs/1802.01436>

[5] D. Minnen, J. Ballé, and G. Toderici, “Joint Autoregressive and Hierarchical
Priors for Learned Image Compression,” *NeurIPS*, 2018.  
<https://arxiv.org/abs/1809.02736>

[6] Z. Cheng, H. Sun, M. Takeuchi, and J. Katto, “Learned Image Compression With
Discretized Gaussian Mixture Likelihoods and Attention Modules,” *CVPR*, 2020,
pp. 7939–7948.  
<https://openaccess.thecvf.com/content_CVPR_2020/html/Cheng_Learned_Image_Compression_With_Discretized_Gaussian_Mixture_Likelihoods_and_Attention_CVPR_2020_paper.html>

[7] D. He et al., “ELIC: Efficient Learned Image Compression with Unevenly Grouped
Space-Channel Contextual Adaptive Coding,” *CVPR*, 2022.  
<https://arxiv.org/abs/2203.10886>

[8] F. Samaria and A. Harter, “Parameterisation of a stochastic model for human face
identification,” *2nd IEEE Workshop on Applications of Computer Vision*, 1994.
Thông tin tập ORL và trích dẫn được ghi trong `data/faces/README`.

[9] E. Agustsson and R. Timofte, “NTIRE 2017 Challenge on Single Image Super-Resolution:
Dataset and Study,” *CVPR Workshops*, 2017. DIV2K được sử dụng trong phạm vi điều
kiện nghiên cứu học thuật do nhà cung cấp công bố:
<https://data.vision.ee.ethz.ch/cvl/DIV2K/>

---

**Tệp số liệu chính:** `runs/faces_bench/`, `runs/pca_face/final/`,
`runs/rd_kodak/final/`, `test_evidence/stage_m4/`, `test_evidence/stage_m5/`,
`test_evidence/stage_m6/`.  
**Mã nguồn phương pháp:** `src/models.py`, `src/losses.py`, `src/train.py`,
`src/codec.py`, `src/pca_features.py`, `src/pca_codec.py`, `src/eval_rd.py`,
`src/semantic_eval.py`.
