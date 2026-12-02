# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603091
Link fork GitHub: https://github.com/Hieudevnekkk/K5-L2-Day18-NguyenMinhHieu-2A202603091-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle Notebook, GPU (CUDA device 0), khoảng 60–70 giây mỗi lượt 400 bước.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `labels`: tập so cấu hình `test_real` có 108 car và 32 person, so với nhãn gán sẵn thì giữ nguyên 140, chỉnh 0, thêm 0, xóa 3. Tập `real_train` có 138 car và 14 person, giữ nguyên 148, chỉnh 1, thêm 3, xóa 28.

Lỗi gán nhãn phổ biến nhất của YOLO26x là gán nắp capo của chính xe quay (dải tối ở mép dưới ảnh, y khoảng 268–300) thành `car`. Lỗi này lặp lại ở hầu hết ảnh train như `r047`, `r053`, `r064`, `r067` (mỗi ảnh hai box thừa) và ở `r019`, `r030` của tập test. Tôi xóa tất cả các box này vì đó không phải vật thể trên đường. Ở `r058` model bỏ sót ba người đứng sát nhau và bị che một phần ở vỉa hè bên phải, nên tôi thêm ba box `person` và kéo dài box người còn lại để sát phần nhìn thấy (từ cao 20 px lên 36 px).

Trường hợp khó quyết định là chiếc xe rất xa trong `r030` (box khoảng 10×19 px). Chiều cao vượt 12 px nhưng chiều rộng dưới ngưỡng khoảng 12×12 px trong quy tắc, và gần như không thấy rõ hình dạng xe, nên tôi xóa. Ngược lại, các người đi bộ nhỏ ở `r058` tuy hẹp (9×37 px) nhưng vẫn nhận ra rõ là người nên tôi giữ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 53.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 61.8 | 64.1 | 59.4 | 86.0 |
| synth_only | 46.7 | 50.7 | 42.7 | 100.0 |

Model `synth_only` đạt 100.0 AP50 trên 24 ảnh mô phỏng nhưng chỉ 46.7 trên 24 ảnh thật, nên domain gap là 53.3 điểm. Recall trên ảnh thật chỉ 36.4% dù precision 92.7%: model ít báo sai nhưng bỏ sót rất nhiều. Theo `results/synth_only_misses.jpg`, ảnh bỏ sót nhiều nhất là `r028` (15/17 vật bị sót, gồm 11 car và 4 person), tiếp theo là `r032` (10/11) và `r011`, `r020` (9 vật). Ở `r028` các xe đỗ thành hàng dọc lề, nhỏ và che nhau, cùng người đứng dưới bóng cây; `synth_only` chỉ tìm được chiếc xe lớn ở gần.

Khác biệt chính giữa hai miền: ảnh CARLA có vật thể to, rõ, đứng riêng lẻ trên nền sạch và ánh sáng đều, còn ảnh thật có nhiều xe nhỏ ở xa, xe đỗ chồng lên nhau, bóng cây loang lổ, ngược sáng và nắp capo xe quay ở mép dưới. Model chỉ học từ simulator không quen với vật nhỏ bị che và kết cấu thật, nên bỏ sót. Ngay cả `real_only` cũng sót nhiều nhất ở `r028` (11/17), cho thấy ảnh này khó với cả hai.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt dùng seed 0 và `freeze: 10`. Mỗi lượt chỉ đổi một yếu tố so với lượt trước. Từ `thu1` đến `thu4` tôi giữ `real: 1`, `iterations: 400`, `imgsz: 480` và không lọc synthetic: `synth.count` lấy ngẫu nhiên theo seed 0 từ cả 448 ảnh mô phỏng. Từ `thu5` trở đi tôi lọc synthetic bằng `night: 0`, `fog: 0` (còn 224 ảnh ban ngày không sương, có cả ảnh mưa), rồi lấy 100 ảnh từ nhóm này.

**thu1 – thêm 200 ảnh mô phỏng.** Giả thuyết: ảnh thật quá ít (30 ảnh), thêm synthetic sẽ cho model thấy nhiều hình dạng xe và người hơn. Thay đổi so với `real_only`: `synth.count` từ 0 lên 200. Kết quả: AP50 thật 68.2 (+6.4), car 68.9, person 67.5, recall 57.9. Synthetic có ích khi trộn với ảnh thật, khác hẳn khi dùng riêng. Quyết định: thử giảm số lượng để xem 200 có quá nhiều không.

**thu2 – giảm còn 100 ảnh mô phỏng.** Giả thuyết: ít synthetic hơn thì tỉ lệ ảnh thật cao hơn, model ít lệch về miền mô phỏng. Thay đổi: `synth.count` 200 → 100. Kết quả: AP50 thật 62.4, chỉ hơn `real_only` 0.6 và thấp hơn `thu1` 5.8 điểm; person tụt về 59.0. Giả thuyết sai: với 30 ảnh thật, 200 ảnh synthetic tốt hơn 100. Tuy vậy tôi giữ `thu2` làm nền cho augmentation để thấy rõ tác động của từng phép biến đổi khi điểm gốc còn thấp.

**thu3 – augmentation đơn giản (lật ngang).** Giả thuyết: xe và người trên đường đối xứng trái phải, lật ngang nhân đôi đa dạng vị trí mà không làm sai nhãn. Thay đổi: thêm `augment.fliplr: 0.5` vào `thu2`. Kết quả: AP50 thật 66.7 (+4.3 so với `thu2`), person tăng 59.0 → 66.9, nhưng precision giảm 76.1 → 73.6. Trong `results/thu3_batch.jpg`, box ở ảnh thật `r059` và `r046` vẫn sát các xe đỗ, và người trong `train-s-01-0056` vẫn có box đúng. Lật ngang chỉ đổi vị trí box theo trục dọc nên không làm sai nhãn. Quyết định: giữ lật ngang, thêm một phép nâng cao.

**thu4 – augmentation nâng cao (mosaic).** Giả thuyết: mosaic ghép 4 ảnh và thu nhỏ vật thể, giúp model quen với vật nhỏ và bối cảnh đông như `r028`. Thay đổi: thêm `augment.mosaic: 1.0` vào `thu3`. Kết quả: AP50 thật 68.9 (+2.2 so với `thu3`, +7.1 so với `real_only`), person 70.7, recall 62.1 cao nhất trong các lượt. Ở `r028`, số vật bị sót giảm từ 13 (`thu1`) xuống 11, và `r020` từ 7 xuống 4. Trong `results/thu4_batch.jpg` mỗi ô ghép cả ảnh thật (`r046`, `r059`) và ảnh CARLA với kích thước khác nhau. Một số box bị cắt ở biên ghép thành mảnh rất mỏng, ví dụ người ở mép trên ô `train-s-03-0009` và `val-s-02-0004` chỉ còn vài pixel, đây là nhãn nhiễu do mosaic sinh ra. Xe buýt CARLA không có box, đúng quy tắc bỏ xe buýt. Quyết định: giữ `fliplr` và `mosaic`, chuyển sang chọn lọc synthetic.

**thu5 – lọc synthetic ban ngày, không sương.** Giả thuyết: 24 ảnh thật đều chụp ban ngày, trời trong, nên bỏ ảnh đêm và sương sẽ cho synthetic giống miền thật hơn. Thay đổi: thêm `synth.night: 0`, `synth.fog: 0` vào `thu4`, vẫn 100 ảnh. Kết quả: AP50 thật 65.7, thấp hơn `thu4` 3.2 điểm; car 67.1 → 65.1, person 70.7 → 66.2. Giả thuyết không được xác nhận: ảnh đêm/sương có thể vẫn giúp model chịu được thay đổi độ sáng và tương phản, hoặc chênh lệch này nằm trong mức nhiễu do đổi nhóm ảnh được bốc. Tôi vẫn giữ bộ lọc để các lượt sau so sánh trên cùng một nhóm synthetic, và chuyển sang tăng trọng số ảnh thật.

**thu6 – lặp ảnh thật 3 lần.** Giả thuyết: 30 ảnh thật quá ít so với 100 ảnh synthetic, lặp ảnh thật giúp model học nhiều hơn từ miền thật. Thay đổi: `real` 1 → 3 (90 lượt ảnh thật). Kết quả: AP50 thật 69.2 (+3.5 so với `thu5`), precision tăng mạnh 79.8 → 84.2, car 70.4. Quyết định: giữ `real: 3`, thử tăng độ phân giải vì lỗi chính vẫn là xe nhỏ ở `r028` (12 vật bị sót).

**thu7 – tăng `imgsz` lên 640.** Giả thuyết: ảnh test có nhiều xe và người nhỏ ở xa, ảnh đầu vào lớn hơn giúp model thấy rõ vật nhỏ. Thay đổi: `imgsz` 480 → 640. Kết quả: AP50 thật 80.3 (+11.1 so với `thu6`), car 79.8, person 80.9, recall 70.0, precision 86.7, đều cao nhất. Số vật bị sót ở `r020` giảm từ 4 xuống 3, ở `r011` từ 5 xuống 2. Đây là thay đổi có ích nhất. Quyết định: thử train lâu hơn.

**thu8 – tăng lên 1200 bước.** Giả thuyết: dữ liệu nhiều hơn và có mosaic nên 400 bước có thể chưa hội tụ. Thay đổi: `iterations` 400 → 1200. Kết quả: AP50 thật 79.6 (−0.7 so với `thu7`), person tăng 80.9 → 83.2 nhưng car giảm 79.8 → 75.9, recall giảm 70.0 → 67.1. Train lâu hơn không giúp, có thể model bắt đầu quá khớp 30 ảnh thật được lặp lại. Tôi vẫn dùng `thu8` làm nền cho hai phép offline để so cùng điều kiện.

**thu9 – dán vật thể từ simulator vào ảnh thật (offline nâng cao).** Giả thuyết: dán thêm xe và người nhỏ vào ảnh thật train sẽ tạo nhiều vật nhỏ trong bối cảnh thật. Thay đổi: thêm `offline` với `copies: 1`, `apply_to: "real"`, `paste_car: 4`, `paste_person: 2` (thêm 30 ảnh biến đổi). Kết quả: AP50 thật 73.9 (−5.7 so với `thu8`), person giảm mạnh 83.2 → 71.4. Trong `results/thu9_augmented.jpg`, người dán vào (ví dụ người áo cam đứng trên vỉa hè ở hàng đầu, người ở lề phải hàng cuối) có màu và độ nét khác hẳn ảnh thật, không có bóng, viền cắt sắc. Model có thể học nhận "người CARLA dán lên" thay vì người thật. Một số xe dán rất nhỏ và nằm đè lên vạch đường, khó tin là xe thật. Quyết định: bỏ phép dán vật thể.

**thu10 – đổi phong cách FDA (offline nâng cao).** Giả thuyết: mượn phổ tần thấp (màu, độ sáng) của ảnh train thật cho ảnh synthetic sẽ giảm domain gap về màu sắc. Thay đổi: so với `thu8`, thêm `offline` với `copies: 1`, `apply_to: "synth"`, `style: "fda"` (thêm 100 bản sao synthetic). Chỉ dùng ảnh `real_train` làm tham chiếu màu, không dùng `test_real`. Kết quả: AP50 thật 79.4 (−0.2 so với `thu8`), car tăng 75.9 → 77.9, person giảm 83.2 → 80.9. Trong `results/thu10_augmented.jpg`, ảnh FDA tối và xanh hơn, có quầng sáng loang và vệt màu tần thấp, nhưng xe, người và box vẫn giữ nguyên vị trí. FDA không làm hỏng nhãn nhưng cũng không cải thiện rõ.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 61.8 | 64.1 | 59.4 | 55.7 | 76.5 | 86.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 46.7 | 50.7 | 42.7 | 36.4 | 92.7 | 100.0 |
| thu7 | 90+100+0 | 400 | 640 | 10 | 80.3 | 79.8 | 80.9 | 70.0 | 86.7 | 99.6 |
| thu8 | 90+100+0 | 1200 | 640 | 10 | 79.6 | 75.9 | 83.2 | 67.1 | 85.5 | 99.9 |
| thu10 | 90+100+100 | 1200 | 640 | 10 | 79.4 | 77.9 | 80.9 | 67.9 | 86.4 | 98.1 |
| thu9 | 90+100+30 | 1200 | 640 | 10 | 73.9 | 76.4 | 71.4 | 66.4 | 85.3 | 99.8 |
| thu6 | 90+100+0 | 400 | 480 | 10 | 69.2 | 70.4 | 67.9 | 60.7 | 84.2 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 68.9 | 67.1 | 70.7 | 62.1 | 79.8 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 68.2 | 68.9 | 67.5 | 57.9 | 79.4 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 66.7 | 66.5 | 66.9 | 57.9 | 73.6 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 65.7 | 65.1 | 66.2 | 56.4 | 79.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 62.4 | 65.7 | 59.0 | 59.3 | 76.1 | 100.0 |

Cấu hình đã chọn: **thu7** (30 ảnh thật lặp 3 lần + 100 ảnh mô phỏng ban ngày không sương, `fliplr: 0.5`, `mosaic: 1.0`, `imgsz: 640`, 400 bước). AP50 trên 24 ảnh thật là 80.3, cao hơn `real_only` 18.5 điểm (61.8 → 80.3). Recall tăng từ 55.7 lên 70.0 và precision từ 76.5 lên 86.7; cả hai lớp đều tăng: car 64.1 → 79.8, person 59.4 → 80.9. Hai yếu tố đóng góp nhiều nhất là tăng độ phân giải lên 640 (+11.1 điểm) và trộn synthetic với ảnh thật (+6.4 điểm ở `thu1`). Các phép offline (dán vật thể, FDA) và train lâu hơn không cải thiện thêm.

Giới hạn của bằng chứng: tôi chọn cấu hình bằng chính 24 ảnh thật dùng để so sánh, chỉ có 140 box trong đó 32 person, nên mỗi người tìm thêm hoặc bỏ sót làm AP50 person đổi khoảng 3 điểm. `thu7`, `thu8` và `thu10` chỉ cách nhau dưới 1 điểm, nhỏ hơn mức dao động có thể có giữa các seed, nên thứ tự giữa ba cấu hình này chưa chắc chắn. Mỗi lượt chỉ chạy một seed, và đổi bộ lọc synthetic cũng đổi nhóm ảnh được bốc, nên một phần chênh lệch (ví dụ `thu5` thấp hơn `thu4`) có thể là nhiễu. Việc chọn cấu hình tốt nhất trên cùng tập này có xu hướng đánh giá quá lạc quan; mức +18.5 điểm cần được xác nhận bằng seed khác hoặc trên tập ảnh thật riêng.
