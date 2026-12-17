# Lựa chọn dataset da liễu — không cố định số nhãn

Cập nhật 13/12/2026 theo yêu cầu mới: bỏ ràng buộc15 nhãn. Ưu tiên nhãn lâm sàng,
bệnh nhân độc lập, quyền sử dụng và khả năng kiểm chứng. Đây là đề xuất trước training;
chưa đổi model/taxonomy, download ảnh, đăng ký truy cập hoặc chạy full training.

## Đề xuất

**Với bản nghiên cứu đầu tiên, ưu tiên PASSION và taxonomy nhóm bệnh chính thức của
nguồn.** Đây là phương án có số case theo nhóm được công bố rõ nhất trong shortlist,
thu từ khám/theo dõi lâm sàng và có split theo bệnh nhân. Giữ phạm vi nghiên cứu hẹp,
không hứa nhận diện toàn bộ bệnh da.

**Nếu MedicalCare cần phạm vi bệnh rộng hơn và dân số tổng quát, ưu tiên audit DermaCon-IN**
để chọn các bệnh đủ bệnh nhân thay vì train toàn bộ245 chẩn đoán. Chưa chốt số lớp của
nguồn này vì chưa lấy được metadata chính thức để đếm. SkinDisNet là phương án bổ sung
hoặc thay thế hẹp, nhưng416 bệnh nhân toàn dataset chưa chứng minh đủ từng lớp.

Không có dataset nào đã được project nghiệm thu hoàn chỉnh bằng ảnh/metadata thô trong
đợt so sánh này. “Ưu tiên” là thứ tự audit/acquisition, không phải PASS để full training.

## Bảng so sánh

Các tổng số là công bố của tác giả/record chính thức; không phải số ảnh đã được project
kiểm tra. Không cộng tổng bệnh nhân giữa các nguồn khi chưa kiểm tra overlap.

| Nguồn | Ảnh / bệnh nhân công bố | Nhãn, nhóm và mức độc lập | Giấy phép | Vai trò đề xuất |
|---|---|---|---|---|
| PASSION | 4.901 ảnh / 1.653 bệnh nhân | Khám/theo dõi; 4 nhóm; patient-wise split; thiên về nhi khoa/da sẫm | PASSION Data Use Public License, phi thương mại, hạn chế tái phân phối | Ưu tiên prototype nghiên cứu hẹp |
| DermaCon-IN | 5.450 ảnh / 3.002 bệnh nhân | Bác sĩ;245 bệnh, hierarchy; schema Subject_ID | Tác giả công bố CC BY-NC-SA4.0 | Ưu tiên mở rộng sau audit từng bệnh |
| SkinDisNet v2 | 1.710 ảnh tiền xử lý /416 bệnh nhân | Chẩn đoán bác sĩ;6 nhãn; publisher mô tả patient reference | CC BY-NC4.0 | Ứng viên thay thế/bổ sung; cần đếm patient từng lớp |
| DDI | 656 ảnh /570 bệnh nhân | Nhãn dựa sinh thiết, bệnh nhân độc lập; hợp bài toán benign/malignant hơn common-rash | Research Use Agreement, phi thương mại | Benchmark hẹp khác mục tiêu hoặc robustness/OOD |
| DermoPed v1 | >46.000 crop /229 bệnh nhân | 9 bệnh, thư mục patient; phần lớn nhi khoa | CC BY4.0, đã kiểm tra Zenodo API | Bổ sung hẹp; crop không làm tăng số patient |
| Fitzpatrick17k | 16.577 ảnh; số patient độc lập chưa xác minh | Atlas;114 nhãn, có vấn đề trùng/nhãn | README CC BY-NC-SA3.0; cần kiểm quyền ảnh gốc | Không ưu tiên nguồn lõi |
| SkinDis-India v2 | Số originals/patient chưa xác minh | Psoriasis/vitiligo; có augmentation | CC BY4.0 theo publisher | Dự phòng sau kiểm tra originals/patient lineage |
| DermNet AI dataset hợp đồng | Nhà cung cấp công bố >60.000 patient cases | Inventory/nhãn/patient grouping phải xác nhận | Trả phí, quyền theo hợp đồng | Lộ trình nếu cần quyền thương mại |
| SkinCAP | 4.000 ảnh dẫn xuất, không phải4.000 patient mới | Caption bác sĩ; dùng ảnh Fitzpatrick/DDI | NC-SA và use agreement/điều kiện ảnh nguồn | Không làm nguồn case độc lập mới |

Nguồn: [PASSION](https://passionderm.github.io/),
[PASSION paper](https://papers.miccai.org/miccai-2024/paper/3722_paper.pdf),
[PASSION license](https://github.com/Digital-Dermatology/PASSION-Evaluation/blob/main/LICENSE.md),
[DermaCon-IN paper](https://papers.nips.cc/paper_files/paper/2025/file/a2c548b2ed3141400d86a235eaa6fad0-Paper-Datasets_and_Benchmarks_Track.pdf),
[DermaCon-IN schema](https://github.com/shan4035/DermaCon-IN-code/blob/main/Metadata_schema.md),
[DermaCon-IN license](https://github.com/shan4035/DermaCon-IN-code#-licensing),
[SkinDisNet paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12664407/),
[SkinDisNet v2](https://data.mendeley.com/datasets/yj3md44hxg/2),
[DDI](https://ddi-dataset.github.io/),
[DermoPed](https://zenodo.org/records/20829589),
[Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k),
[SkinDis-India](https://data.mendeley.com/datasets/r7kdbj2wym/2),
[DermNet AI dataset](https://dermnetnz.org/dermatology-image-dataset),
[SkinCAP](https://huggingface.co/datasets/joshuachou/SkinCAP/blob/main/README.md).

## Phương án A: PASSION cho prototype nghiên cứu có phạm vi rõ

Giữ nhóm của nguồn; các mã dưới đây là tên đề xuất cho artifact mới, chưa sửa code:

| Nhãn nhóm | Case công bố trong paper | Cách diễn giải |
|---|---:|---|
| ECZEMA_GROUP | 414 | Nhóm eczema theo ontology của nguồn; không đồng nghĩa phân biệt mọi subtype |
| FUNGAL_GROUP | 579 | Nhóm nấm; không tự đổi tất cả thành tinea |
| SCABIES | 471 | Ghẻ |
| OTHER_IN_DATASET | 189 | Các bệnh còn lại có mặt trong tập; không phải mọi bệnh ngoài đời |
| **Tổng** | **1.653** | Số case từ bảng paper, chưa đếm lại patient IDs trong raw metadata |

Có thể benchmark bốn nhóm theo nguồn. Nếu sản phẩm cần đầu ra bệnh cụ thể hơn, chỉ giữ
các bệnh/nhóm được bác sĩ duyệt sau khi đọc nhãn chi tiết; không tự nâng coarse labels
thành chẩn đoán cụ thể. `OTHER_IN_DATASET` khác với `UNKNOWN`/OOD: model vẫn cần cơ chế
abstention cho đầu vào không phù hợp hoặc thiếu chắc chắn.

191 case có cờ `Impetiginized` có thể kèm bệnh khác; không tạo một lớp IMPETIGO thuần bằng
cờ này. Không dùng tỷ lệ/benchmark của tác giả để tuyên bố hiệu quả của MedicalCare.

Ưu điểm: số case theo nhóm lớn hơn các nhóm hiếm SCIN, nguồn lâm sàng, patient split và
license được công bố. Hạn chế: miền tuổi/skin tone/địa lý có thể khác người dùng MedicalCare;
không được suy diễn hiệu quả người lớn hoặc người Việt. Cần giữ test độc lập và audit
subgroup. Access yêu cầu đăng ký; chưa gửi form hoặc cung cấp thông tin thay người dùng.

## Phương án B: DermaCon-IN cho phạm vi rộng hơn

Tài liệu công khai mô tả245 chẩn đoán bác sĩ, metadata `Subject_ID`, `Disease_label`,
`Confidence`, `Quality`, `Gradability`. Thay vì chọn15 lớp trước, chọn các bệnh có label
rõ, patient IDs đầy đủ và đủ mẫu cho bốn split; số lớp là kết quả audit, không là chỉ tiêu.
Không gom bệnh chỉ để đủ mẫu, và không dùng nhóm “No Definite Diagnosis” làm bệnh xác định.

Metadata phải xác nhận số bệnh nhân từng bệnh, bệnh phối hợp, lần khám lặp và split
patient-wise. Một bệnh nhân có nhiều bệnh vẫn ở cùng một split. Tổng3.002 patient của245
bệnh không đảm bảo bất kỳ shortlist cụ thể nào đủ mẫu.

Hiện trang/API [Dataverse chính thức](https://doi.org/10.7910/DVN/W7OUZM) trảHTTP403 khi
truy cập tự động; repository tác giả chỉ có schema/code trong tree đã đọc, không có CSV.
Do đó chưa có số patient/class được nghiệm thu. Không thay bằng mirror không rõ quyền.

Đây là lựa chọn phù hợp hơn nếu cần nhiều bệnh và quần thể rộng hơn PASSION, nhưng
chưa nên full training khi chưa lấy và kiểm tra metadata bản chính thức.

## Phương án C: SkinDisNet nếu cần bài toán nhỏ trên ảnh smartphone

Paper công bố6 nhãn và ảnh gốc/tiền xử lý:
Atopic Dermatitis70, Contact Dermatitis477, Eczema466, Scabies343,
Seborrheic Dermatitis79, Tinea Corporis275. Tổng1.710 ảnh từ416 bệnh nhân.

Điểm kiểm tra: đếm patient từng lớp, patient-image mapping và originals. Không đếm11.970
ảnh augmented thành patient mới. Atopic Dermatitis/Eczema có thể chồng lấn về khái niệm;
phải định nghĩa target với bác sĩ trước khi giữ riêng hoặc gộp. Contact Dermatitis chỉ
nên giữ ở độ chi tiết nguồn có, không tự tách allergic/irritant. Lớp không đủ patient bị
loại hoặc chờ bổ sung, không giảm acceptance criteria để giữ tất cả6 nhãn.

## Lộ trình nếu dùng thương mại

Các nguồn có NonCommercial không mặc định đáp ứng mục tiêu thương mại; cần xác nhận
quyền train/test, phát hành weights, inference, lưu trữ và xử lý ảnh theo đúng điều kiện.
Với mục tiêu này, ưu tiên clinic collection có đồng thuận hoặc hợp đồng clinical-photo.

DermNet AI dataset là dữ liệu trả phí riêng, chưa có inventory hay báo giá từng lớp được
xác nhận. Không lấy ảnh website miễn phí: [điều khoản](https://dermnetnz.org/image-licence)
cấm sử dụng chúng cho AI training/testing. CC BY4.0 rõ hơn ở một số nguồn nhỏ không làm
chúng tự động đủ patient hoặc đủ độ phủ cho bài toán rộng.

## Điều kiện trước full training

1. Chốt nhiệm vụ nghiên cứu và miền người dùng; chọn A nếu chấp nhận nhóm bệnh/phạm vi
   hạn chế, B nếu cần độ phủ rộng, C nếu phù hợp các bệnh nhỏ của nguồn.
2. Có quyền truy cập và license/version receipts chính thức; chưa dùng link mirror hoặc
   điều khoản của code thay cho quyền ảnh. Giữ dữ liệu và quyền từng nguồn tách bạch.
3. Bác sĩ duyệt taxonomy và quy tắc bệnh phối hợp. Lập bảng ảnh gốc/patient/case mỗi lớp
   sau loại nhãn không rõ; không thay patient ID thiếu bằng image ID.
4. Kiểm tra ảnh, hash, near-duplicates, originals/crops/augmentation và patient lineage.
   Mọi ảnh cùng người, lần khám lặp hoặc duplicate cluster phải ở cùng split.
5. Giữ split test chính thức khi phù hợp; chia train/validation/calibration từ development
   theo patient. Không chọn taxonomy/hyperparameter bằng kết quả final test.
6. Chốt số patient tối thiểu từ mục tiêu nghiên cứu, learning curves và độ bất định
   class-wise. Mốc30 chỉ là engineering floor, không phải đủ cho đánh giá lâm sàng.
7. Đánh giá external-site/age/skin-tone, calibration, UNKNOWN và safety. Số case/lớp nhỏ
   không được che bằng accuracy tổng hoặc augmentation.
8. Chạy smoke pipeline giới hạn trên manifest mới, rồi mới xét full research training.
   Giữ EfficientNet-B0/ONNX/Agent hiện tại, không thêm framework hoặc thay frontend.

## Bằng chứng và trạng thái

Cập nhật 2026-12-13: đã tìm đúng repository `Digital-Dermatology/PASSION_project`
và audit `label.csv` cùng `PASSION_split.csv` ở revision cố định. Có 1.653 patient có
nhãn, 1.655 ID trong official split; hai ID thiếu annotation (một TEST, một TRAIN).
Nhận định trước đó không có CSV chỉ áp dụng tree PASSION-Evaluation đã đọc, không
áp dụng repository nguồn. Chưa có quyền/ảnh PASSION; chưa xác thực tổng ảnh công bố.

Đã triển khai profile PASSION, adapter extension chuẩn hóa và pipeline dùng chung.
Chi tiết metadata, blockers, code và test evidence được hợp nhất tại
[Skin Analysis](SKIN_ANALYSIS.md). Không full training hay sửa frontend.
Các nguồn khác vẫn ở trạng thái nghiên cứu/schema; không suy diễn patient counts
đã kiểm chứng từ các tổng số công bố. Giữ dữ liệu và giấy phép từng nguồn riêng.
