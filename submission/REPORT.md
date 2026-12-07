# Báo cáo Lab 21: tra giao dịch tương tự trong luồng phê duyệt thẻ

Họ tên: Trần Tuấn Anh · MSSV: 2A202603909 · Mã học viên (`--team`): `2A202603909`

Máy đo: CPU Intel Core i7-10750H @ 2.60 GHz, số lõi 6 lõi vật lý / 12 luồng, RAM 15,8 GB, hệ điều hành Windows 10 Pro + Docker Desktop 29.9.3 (WSL2), compose dùng `compose.yaml` (không thêm `compose.small.yaml`; Postgres ghim lõi 0–3, Qdrant lõi 4–7, load generator chạy trên host tranh các lõi còn lại).

Quy ước: mọi con số lấy từ `results/`. Ghi đường dẫn tệp và tham số sau mỗi số.

**Ghi chú môi trường (ảnh hưởng tới số đo, không sửa tệp frozen):**
- Không có `lab21-paysim.zip`; tải `paysim.csv` từ mirror Hugging Face `kohdified/synthetic-financial-data` và để `bank-prepare` sinh lại tập con (seed 21). `paysim-tx-100k.parquet` và `paysim-stats.json` sinh ra **khớp checksum** trong `data/SHA256SUMS`.
- Trên máy này mỗi kết nối psycopg tới `localhost` treo ~130 s (thử `::1` trước). Lượt `ramp` đầu tiên vì vậy cho 0 QPS (dòng `nan` trong `results/ramp.csv`, đường màu xanh lúc 22:15 trong `ramp.png`). Mọi lệnh sau đó chạy với biến môi trường libpq `PGHOSTADDR=127.0.0.1`; không sửa `lab.py`/`vlab/`.
- Máy tự vào sleep ~1 giờ giữa lượt `fraud --index hnsw` thứ 2, nên dòng đó có `build_s` = 3650,87 là thời gian ngủ, không phải thời gian build. Các cột recall/catch không bị ảnh hưởng.
- `faiss-ivfpq` (B1b, tuỳ chọn) lỗi trên bản faiss Windows khi đọc index bằng mmap (`could not load ArrayInvertedLists as ... "ilod"`), nên không có số B1b.

## Phần A: ngân sách SLO

**A1.** Bảng chia ngân sách 100 ms (p99 end-to-end):

| Bước trong luồng phê duyệt | Ước lượng (ms) | Lý do |
|---|---:|---|
| Mạng vào: POS/switch → gateway ngân hàng, TLS, giải mã ISO 8583 | 10 | Một chặng mạng trong DC + parse bản tin |
| Làm giàu dữ liệu: tra hồ sơ thẻ/khách, velocity, feature trước giao dịch | 15 | 1–2 lần tra key-value/feature store |
| Rule engine (hạn mức, blacklist, quốc gia, MCC) | 10 | Luật cứng, chạy trong bộ nhớ |
| **Tra vector top-k giao dịch tương tự** | **≤ 25 (p99)** | Phần còn lại sau các bước bắt buộc; một truy vấn ANN đo được p99 vài ms (Phần B), nên 25 ms là đủ kể cả khi tải cao |
| Model chấm điểm (GBM/NN) dùng điểm kNN làm feature | 15 | Suy luận model đã nạp sẵn |
| Quyết định + ghi audit log (đồng bộ phần tối thiểu) | 5 | Phần log đầy đủ ghi bất đồng bộ |
| Mạng trả về | 10 | Chặng ngược lại |
| Dự phòng (GC pause, retry 1 lần, jitter) | 10 | Không có dự phòng thì một gai nhỏ cũng làm vỡ 100 ms |
| **Tổng** | **100** | |

Vì sao đặt SLO trên p99, không đặt trên trung bình: mỗi giao dịch đi qua *mọi* bước nối tiếp, nên một bước chậm làm chậm cả giao dịch. Nếu chỉ yêu cầu trung bình 25 ms, 1–5% giao dịch có thể mất 50–70 ms ở bước này (ở `results/ramp.csv`, 64 client cho mean 25,55 ms nhưng p99 66,65 ms) và quá ngân sách, rơi sang giám sát bất đồng bộ, đúng lúc tải cao là lúc gian lận dễ lọt. Trung bình còn che giấu đuôi do hàng đợi; p99 phản ánh trải nghiệm của 1% giao dịch xấu nhất, và ở 2 000 TPS thì 1% là 20 giao dịch mỗi giây.

**A2.** Exact search trên PaySim (`results/fraud.csv`, dòng `index=none`, 70 119 dòng × 10 chiều, 1 client): **p50 = 12,57 ms, p99 = 14,80 ms**, catch@1% = 0,8915, AUC = 0,9796. Ở quy mô này exact vẫn nằm trong 25 ms nhưng đã dùng ~59% ngân sách và mỗi truy vấn là một lần quét tuần tự trên ~1 lõi, nên 4 lõi chỉ phục vụ được cỡ 4 / 12,6 ms ≈ 320 truy vấn/s, thấp hơn nhiều so với 2 000 TPS. Exact là O(n): 14,80 ms / 70 119 dòng ≈ 0,21 µs/dòng, nên p99 chạm 25 ms ở khoảng **~118 000 dòng** với 1 client, và sớm hơn nhiều khi có đồng thời. Kết luận: ở 70K dòng chưa *bắt buộc* ANN về độ trễ, nhưng đã cần ANN về thông lượng; từ ~100K dòng trở lên thì bắt buộc. Ở 100 triệu dòng, exact ước ~14,80 ms × 1 426 ≈ 21 s mỗi truy vấn.

**A3.** `results/ramp.csv` và `results/ramp.png` (`pg-hnsw`, `ef_search=40`, đường màu cam lúc 22:34):

| conc | QPS | mean (ms) | p99 (ms) | L=X·R | srvCPU |
|---:|---:|---:|---:|---:|---:|
| 1 | 676,3 | 1,48 | 2,20 | 1,00 | 0,68 |
| 4 | 2 148,6 | 1,86 | 2,77 | 4,00 | 2,64 |
| 8 | 2 675,2 | 2,99 | 6,09 | 8,00 | 3,82 |
| 16 | 2 638,4 | 6,07 | 15,21 | 16,02 | 3,95 |
| 32 | 2 581,6 | 12,41 | 29,15 | 32,04 | 3,89 |
| 64 | 2 511,0 | 25,55 | 66,65 | 64,16 | 3,82 |

**Đầu gối ở 8 client:** QPS tăng gần tuyến tính tới 8 client rồi đứng ở ~2 650, vì server đã dùng ~3,8–3,95 trên 4 lõi được ghim. Sau đầu gối, thêm client chỉ làm latency tăng (mean gấp đôi mỗi lần gấp đôi client). Cột `L=X*R` khớp `conc` ở mọi mức (8,00; 16,02; 32,04; 64,16), đúng định luật Little cho closed loop. Với p99 ≤ 25 ms, một bản sao phục vụ an toàn ở ≤ 16 client (p99 15,21 ms, ~2 640 QPS); ở 32 client p99 = 29,15 ms là đã vượt.
**Số replica cho 2 000 TPS:** nếu dùng số đọc thuần (~2 640 QPS ở 16 client) và chỉ chạy tới ~70% công suất để giữ đuôi, mỗi replica nhận ~1 850 TPS, tức cần 2 replica. Nhưng giờ cao điểm còn có ghi và xoá đồng thời: cấu hình đua (Phần D) đạt 1 764,3 QPS ở p99 20,13 ms. 2 000 / 1 764 ≈ 1,13, tức cần 2 replica, cộng 1 replica dự phòng N+1 để một máy hỏng hoặc đang build lại index vẫn giữ SLO: **3 replica** như máy này. Đây là số closed loop; tải thật là open loop nên cần thêm biên (xem E6).

## Phần B: index và đánh đổi

**B1.** Bảng cấu hình (`results/sweep.csv`, QPS đo ở closed loop 8 client; build/dung lượng/RAM từ output `build` lưu trong cột `build_s`, `size_mb`, `mem_mb` của `sweep.csv`; RAM là `docker stats` của container, gồm cả page cache). Kèm `results/pareto.png`.

| engine | `--opt` | build (s) | dung lượng (MB) | RAM (MB) | `--set` rẻ nhất đạt recall ≥ 0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| `pg-hnsw` | mặc định (m=16, ef_construction=64) | 70,4 | 371,1 (index) | 839,7 | `ef_search=20` | 0,9071 | 3 545,9 |
| `pg-halfvec` | mặc định | 54,8 | 185,6 (index) | 856,2 | `ef_search=20` | 0,9047 | 3 496,8 |
| `pg-vchordrq` | mặc định (lists=300) | 11,7 | 394,4 (index) | 886,2 | `probes=10` | 0,9071 | 2 211,5 |
| `qd-int8` | mặc định (m=16, ef_construct=64) | 9,1 (+8,2 nạp) | 755 (disk) | 881,7 | `ef=32` | 0,9063 | 762,5 |
| `pg-hnsw` | `m=8,ef_construction=32` | 23,3 | 371,1 (index) | 1 037,3 | `ef_search=60` | 0,9004 | 2 945,0 |

- **VectorChord so với HNSW:** build nhanh hơn **6,0×** (11,7 s so với 70,4 s), vì IVF chỉ cần k-means 300 tâm cụm rồi gán vector, còn HNSW phải chèn từng vector vào đồ thị bằng một lần tìm kiếm `ef_construction`. Cái giá: ở cùng recall, QPS thấp hơn (0,907: 2 212 so với 3 546; ~0,955: 1 572 ở `probes=20` so với 2 610 ở `ef_search=40`), vì mỗi truy vấn phải quét toàn bộ các cụm được probe (~316 vector/cụm) rồi tính lại khoảng cách, trong khi HNSW chỉ duyệt vài trăm nút. Index cũng không nhỏ hơn (394,4 MB). Ưu điểm lớn của VectorChord lộ ra ở Phần D: insert rẻ (insert lag p99 0,10 s).
- **`halfvec`:** index giảm từ 371,1 xuống 185,6 MB (**−50%**), vì mỗi chiều lưu 2 byte thay vì 4. Ở `ef_search=40`, QPS là 2 672,2 so với 2 609,8 (+2,4%) và recall gần như không đổi (0,9537 so với 0,9535). QPS *có thể* tăng vì cùng số nút duyệt nhưng đọc nửa số byte: nhiều trang index nằm gọn trong `shared_buffers` 1 GB hơn, ít băng thông bộ nhớ hơn cho mỗi phép tính khoảng cách. Tuy nhiên +2,4% nhỏ hơn dao động giữa các lần build đo ở B2 (~6,6%), nên trên máy này **chưa khẳng định được** halfvec nhanh hơn; lợi ích chắc chắn là dung lượng.
- **Qdrant `qd-int8`** có độ trễ 1 client ~4,8 ms gần như không đổi từ `ef=16` tới `ef=256` (p50 4,78 → 5,37 ms), và server chỉ dùng ~1,36 lõi khi dượt (`results/churn-qd-int8-*.json`). Chi phí nằm ở đường client Python + gRPC qua mạng Docker Desktop trên Windows, không nằm ở index. Tôi đã kiểm tra bằng script riêng: đổi `localhost` sang `127.0.0.1` không đổi gì (~5,2 ms). Vì vậy QPS Qdrant trên máy này không đại diện cho engine.
- **`m=8, ef_construction=32`:** dung lượng index giống hệt m=16 (371,1 MB), vì với 768 chiều mỗi tuple index chứa nguyên vector 3 KB và một trang 8 KB chỉ chứa được 2 tuple: dung lượng bị chi phối bởi vector, không bởi danh sách hàng xóm. Đồ thị thưa hơn nên cần `ef_search` lớn hơn cho cùng recall (0,90 ở 60 so với 20), nhưng build nhanh gấp 3 (23,3 s) và insert rẻ hơn nhiều (Phần D).

**B2.** Ba lần chạy lại cùng một điểm (cấu hình: `pg-hnsw` mặc định, `ef_search=40`, cùng một index, ba dòng cuối nhóm `pg-hnsw` trong `results/sweep.csv`): QPS **2 783,5 / 2 776,9 / 2 730,4** (chênh tối đa 53 QPS ≈ 1,9%), p99(c=8) 6,06 / 5,63 / 5,55 ms, recall **0,9542 cả ba lần** (bộ truy vấn và index cố định nên recall tất định). Cùng điểm đó trên một *lần build khác* (sweep đầu tiên) cho 2 609,8 QPS và recall 0,9535: chênh 6,6% QPS và 0,0007 recall. Trên PaySim, ba lần build HNSW m=16 cho recall ở `ef_search=40` là 0,9773 / 0,9437 / 0,9684, chênh tới 0,034 (`results/fraud.csv`). **Ngưỡng khác biệt đáng tin:** QPS chênh > ~7% (lớn hơn dao động giữa các lần build), recall chênh > ~0,01 trên Cohere và > ~0,03 trên PaySim; dưới mức đó phải chạy lại nhiều lần trước khi kết luận.

**B3.** Bảng PaySim (`results/fraud.csv`; bộ nhớ 70 119 dòng tới step 327, 9 526 truy vấn gồm 4 526 gian lận; k=10):

| index | tham số | recall@k | fill | catch@1% | AUC | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| exact | — | 1,0000 | 1,00 | 0,8915 | 0,9796 | 14,80 |
| hnsw m=16, efc=64 (build 1) | ef_search=5 | 0,4887 | 0,5006 | 0,8705 | 0,9676 | 0,68 |
| hnsw m=16, efc=64 (build 1) | ef_search=100 | 0,9815 | 1,00 | 0,8915 | 0,9795 | 0,91 |
| hnsw m=16, efc=64 (3 build) | ef_search=5 | 0,482–0,490 | 0,5006 | 0,8615–0,8939 | 0,964–0,968 | 0,68–1,19 |
| hnsw m=16, efc=64 (3 build) | ef_search=40 | 0,944–0,977 | 1,00 | 0,8677–0,8891 | 0,976–0,979 | 0,78–3,33 |
| hnsw m=4, efc=16 (build 1) | ef_search=40 | 0,6176 | 1,00 | 0,8153 | 0,9645 | 0,72 |
| hnsw m=4, efc=16 (build 2, 3) | ef_search=40 | 0,9125 / 0,9135 | 1,00 | 0,8915 / 0,8867 | 0,979 / 0,980 | 0,71 / 0,82 |
| ivfflat lists=265 | probes=1 | 0,8750 | 0,9995 | 0,8920 | 0,9785 | 0,80 |
| ivfflat lists=265 | probes=2 | 0,9787 | 1,00 | 0,8906 | 0,9796 | 0,88 |

- **B3a.** Có `fill` < 1 ở mọi dòng `hnsw.ef_search=5` (fill 0,50) và ở `ivfflat probes=1` (0,9995). Với HNSW, pgvector lấy tối đa `hnsw.ef_search` ứng viên từ index; `ef_search=5` < k=10 nên mỗi truy vấn chỉ trả 5 dòng. Với IVFFlat `probes=1`, một số truy vấn rơi vào cụm có ít hơn 10 dòng nên trả thiếu. **Không có exception nào**: SQL `LIMIT 10` hợp lệ khi trả ít dòng hơn, và điểm vẫn được tính từ những gì trả về. Phát hiện trong production bằng metric **fill = số dòng trả về / k** (histogram hoặc tỉ lệ truy vấn có < k dòng), cảnh báo khi > 0; kèm recall lấy mẫu định kỳ so với exact trên một tập truy vấn shadow.
- **B3b.** (i) m=16 với `ef_search=5` so với `ef_search=100` (build 1): recall giảm 0,9815 → 0,4887 (**−0,49**) nhưng catch@1% chỉ giảm 0,8915 → 0,8705 (**−0,021**); qua 3 build, catch ở `ef_search=5` là 0,8615–0,8939, nằm trong dao động giữa các build. (ii) m=4 build 1: recall giảm còn 0,6176 (−0,38) nhưng catch giảm 0,8915 → 0,8153 (**−0,076**), gấp ~3,6 lần mức (i) dù recall giảm ít hơn. Hai build m=4 còn lại cho recall 0,91 và catch ≈ exact: build m=4 dao động rất mạnh (đồ thị bậc 4 dễ bị đứt thành các vùng không nối được). **Cơ chế:** điểm = trung bình nhãn có trọng số 1/(d + 0,001), nên vài hàng xóm *gần nhất* quyết định điểm. Gian lận PaySim tụ thành cụm chặt (97,6% ca gian lận là "rút cạn tài khoản", `bank-prepare` fidelity), nên giao dịch gian lận mới thường có hàng xóm gần như trùng. Cắt `ef_search=5` vẫn giữ đúng 5 hàng xóm *tốt nhất*, chỉ bỏ hàng xóm xa có trọng số nhỏ, nên recall@10 giảm một nửa mà điểm gần như không đổi. Đồ thị m=4 hỏng thì bộ tìm kiếm mắc kẹt ở sai vùng và trả về hàng xóm không phải gần nhất, mất đúng những hàng xóm quyết định, nên catch giảm. **Kết luận cho hội đồng:** đặt SLO trên **cả hai**. Recall@k là guardrail kỹ thuật: đo liên tục, không cần nhãn, phát hiện index hỏng sớm. Catch@1% FPR là chỉ số nghiệp vụ, đo offline định kỳ khi có nhãn. Riêng recall có thể báo động giả (ef nhỏ) hoặc bỏ sót (m=4 tuỳ build); riêng catch thì đến chậm vì nhãn gian lận cần thời gian xác nhận.
- **B3c.** Exact có p99 14,80 ms, tức nằm trong ngân sách ở 70K dòng nhưng tốn ~1 lõi trong ~12 ms mỗi truy vấn. HNSW/IVFFlat cho p99 0,7–0,9 ms (`fraud.csv`), rẻ hơn **~16–20 lần** với catch ngang exact (0,889–0,892 so với 0,8915). Vậy ở quy mô nhỏ, ANN mua **thông lượng và biên độ trễ** (một replica 4 lõi phục vụ được hàng nghìn thay vì vài trăm truy vấn/s) chứ không mua độ chính xác. Ở 100 triệu giao dịch: exact tăng tuyến tính, ước ~21 s mỗi truy vấn (×1 426), vô dụng trong luồng đồng bộ. ANN chỉ duyệt một phần nhỏ dữ liệu (HNSW ~log n bước, IVF chỉ `probes`/`lists` cụm) nên vẫn ở mức ms. Chi phí chuyển sang bộ nhớ: 100M × 10 chiều × 4 B ≈ 4 GB vector, cộng đồ thị, vẫn vừa RAM; với embedding 768 chiều sẽ là ~300 GB, cần nén (halfvec/int8/RaBitQ) hoặc index trên đĩa.
- **B3d.** Tỉ lệ gian lận theo tuần của PaySim (`data/paysim/paysim-stats.json`, `fraud_rate_by_week`): 0,00225 / 0,00149 / 0,00335 / **0,01881 / 0,02815**, tức tăng ~8–12 lần ở tuần 3–4. Bộ nhớ chỉ chứa giao dịch tới step 327 (~tuần 2), còn truy vấn lấy từ các tuần sau. Khi hồ sơ gian lận trong bộ nhớ "già", các kiểu gian lận mới (số tiền, giờ, loại tài khoản đích khác) không có hàng xóm gần đã gắn nhãn, nên điểm kNN của chúng thấp và **catch giảm dần theo thời gian** dù recall vẫn cao: index trả đúng hàng xóm gần nhất, nhưng hàng xóm gần nhất đã không còn đại diện. Đây là lý do luật độ tươi ở Phần D (insert lag p99 ≤ 2 s): ca gian lận vừa xác nhận phải tra được ngay để chặn các giao dịch cùng kiểu tiếp theo. Cần thêm theo dõi catch theo cửa sổ thời gian và cân nhắc trọng số theo tuổi hồ sơ. Lab không đo trực tiếp catch theo tuần; đây là lập luận từ phân phối nhãn.

## Phần C: lọc theo chi nhánh và RLS

Bảng Phần C (`results/branch.csv`; 180 000 giao dịch, 300 truy vấn, k=10, ef_search=40; p99 là 300 truy vấn với 1 client):

| chi nhánh (tỉ lệ) | chế độ | fill | recall | p99 (ms) | `foreign_rows` | `plan` |
|---|---|---:|---:|---:|---:|---|
| 1 (9,78%) | post-filter | 0,40 | 0,3673 | 0,93 | 0 | HNSW index scan |
| 1 (9,78%) | iterative-strict | 1,00 | 0,9210 | 1,24 | 0 | HNSW index scan |
| 1 (9,78%) | iterative-relaxed | 1,00 | 0,9243 | 1,99 | 0 | HNSW index scan |
| 1 (9,78%) | exact-btree | 1,00 | 1,0000 | 9,61 | 0 | btree bitmap + sort |
| 1 (9,78%) | rls | 0,40 | 0,3673 | 2,88 | 0 | HNSW index scan |
| 1 (9,78%) | rls-iterative | 1,00 | 0,9210 | 3,25 | 0 | HNSW index scan |
| 1 (9,78%) | qdrant | 1,00 | 1,0000 | 8,68 | 0 | filtered HNSW, 17 605 điểm khớp |
| 18 (1,04%) | post-filter | 0,05 | 0,0470 | 0,91 | 0 | HNSW index scan |
| 18 (1,04%) | iterative-strict | 1,00 | 0,9097 | 7,03 | 0 | HNSW index scan |
| 18 (1,04%) | iterative-relaxed | 1,00 | 0,9377 | 5,90 | 0 | HNSW index scan |
| 18 (1,04%) | exact-btree | 1,00 | 1,0000 | 2,22 | 0 | btree bitmap + sort |
| 18 (1,04%) | rls | 0,05 | 0,0470 | 3,06 | 0 | HNSW index scan |
| 18 (1,04%) | rls-iterative | 1,00 | 0,9097 | 9,27 | 0 | HNSW index scan |
| 18 (1,04%) | qdrant | 1,00 | 1,0000 | 6,44 | 0 | payload-index scan (exact), 1 864 điểm |
| 95 (0,20%) | post-filter | 0,01 | 0,0063 | 0,95 | 0 | HNSW index scan |
| 95 (0,20%) | iterative-strict | 1,00 | 0,9117 | 38,79 | 0 | btree bitmap + sort (EXPLAIN) |
| 95 (0,20%) | iterative-relaxed | 1,00 | 1,0000 | 0,94 | 0 | btree bitmap + sort |
| 95 (0,20%) | exact-btree | 1,00 | 1,0000 | 0,90 | 0 | btree bitmap + sort |
| 95 (0,20%) | rls | 1,00 | 1,0000 | 2,89 | 0 | btree bitmap + sort |
| 95 (0,20%) | rls-iterative | 1,00 | 1,0000 | 2,91 | 0 | btree bitmap + sort |
| 95 (0,20%) | qdrant | 1,00 | 1,0000 | 9,21 | 0 | payload-index scan (exact), 358 điểm |

- **C1.** HNSW lọc *sau* index: index đưa ra tối đa `ef_search` = 40 ứng viên rồi `WHERE`/policy RLS mới loại dòng chi nhánh khác. Số dòng kỳ vọng = 40 × tỉ lệ chi nhánh; fill kỳ vọng = số đó / k:
  - 9,78%: 40 × 0,0978 = 3,9 dòng, fill ≈ 0,39; **đo 0,40** (post-filter và rls).
  - 1,04%: 40 × 0,0104 = 0,41 dòng, fill ≈ 0,04; **đo 0,05** (post-filter và rls).
  - 0,20%: 40 × 0,0020 = 0,08 dòng, fill ≈ 0,008; **đo 0,01** (post-filter). Riêng `rls` ở chi nhánh này có fill 1,00 vì planner chọn đường btree (C2).

  Số đo khớp công thức. Một giao dịch viên ở chi nhánh 1% sẽ thấy trung bình **0–1 giao dịch tương tự thay vì 10**; phần lớn truy vấn trả về rỗng, và màn hình hiện "không có giao dịch tương tự" hoặc một điểm gian lận tính từ một hàng xóm duy nhất, không có lỗi nào báo ra. Kiểm thử chỉ đếm "0 dòng của chi nhánh khác" sẽ **báo đạt dù hệ thống đang hỏng**: kết quả rỗng không bao giờ rò rỉ, nên post-filter và rls đều có `foreign_rows` = 0 trong khi recall chỉ 0,047. Kiểm thử phải đi kèm điều kiện fill = min(k, số dòng chi nhánh) và recall so với exact trên chính chi nhánh đó.
- **C2.** Ở chi nhánh nhỏ nhất (95, 0,20%, 358 dòng), `exact-btree`, `iterative-relaxed`, `rls` và `rls-iterative` đều có plan **btree bitmap + sort**: planner ước số dòng khớp nhỏ nên lấy cả 358 dòng qua btree `branch_id` rồi tính khoảng cách chính xác và sắp xếp. Vì là exact nên recall = 1,0000, với p99 chỉ 0,90 ms. Dòng `iterative-strict` cũng ghi plan btree nhưng đo được recall 0,9117 và p99 38,79 ms, tức hành vi của một lần quét HNSW lặp phải duyệt rất nhiều tuple mới gom đủ 10 dòng. Cột `plan` lấy từ `EXPLAIN` với tham số cụ thể (custom plan), còn phép đo chạy bằng prepared statement; nhiều khả năng sau vài lần thực thi Postgres đã chuyển sang generic plan (không biết giá trị `branch_id`, ước theo tỉ lệ trung bình) và chọn HNSW. Đây là bẫy cần kiểm bằng `EXPLAIN ANALYZE` trên đúng câu lệnh prepared. Exact-btree ở chi nhánh 10% (17 605 dòng) tốn p99 **9,61 ms**, gấp ~10 lần ở chi nhánh 0,2% (0,90 ms) và ~4 lần ở chi nhánh 1% (2,22 ms), tăng gần tuyến tính theo số dòng của chi nhánh. **Luật chọn đường đề xuất:** chi nhánh ≤ ~1% (≤ ~2 000 dòng) thì exact qua btree (recall 1,0, p99 ≤ 2,2 ms); chi nhánh lớn hơn thì HNSW với `iterative_scan = relaxed_order` cộng sắp xếp lại ở ngoài (recall ~0,92, p99 ≤ 2 ms ở chi nhánh 10%). Ngưỡng nên chọn theo số dòng thực của chi nhánh (đọc từ thống kê), và ép đường bằng câu SQL riêng thay vì phó mặc planner, vì generic plan có thể chọn sai.
- **C3.** `iterative-strict` bắt index trả kết quả đúng thứ tự khoảng cách qua từng vòng quét thêm, còn `iterative-relaxed` cho phép thứ tự lệch nhẹ giữa các vòng nên dừng sớm hơn. Ở chi nhánh 1%: relaxed cho recall 0,9377 với p99 5,90 ms, strict cho 0,9097 với 7,03 ms. Ở chi nhánh 10%: 0,9243 so với 0,9210, nhưng p99 1,99 so với 1,24 ms (khác biệt dưới 2×, nằm trong dao động của p99 với 300 truy vấn). Relaxed đổi **tính đúng thứ tự** lấy **ít công quét hơn** ở chi nhánh nhỏ. Vì kết quả của relaxed không đảm bảo sắp xếp, truy vấn phải gom ứng viên trong một CTE `MATERIALIZED` rồi `ORDER BY` khoảng cách và `LIMIT k` ở truy vấn ngoài. Nếu quên, `LIMIT k` cắt k dòng *đầu tiên được phát ra* chứ không phải k dòng gần nhất, nên có thể bỏ hàng xóm gần hơn; và vì điểm gian lận phụ thuộc thứ tự và khoảng cách, top-k sai thứ tự làm điểm sai mà không có lỗi nào báo ra. `MATERIALIZED` cũng cần để planner không gộp CTE vào truy vấn ngoài và đẩy `ORDER BY` trở lại index.
- **C4.** Kết quả `leak` (`results/leak-20261207-235107.json`; chi nhánh 18 có 1 864 dòng, chi nhánh 1 có 17 605 dòng):

| phép thử | số dòng thấy | dòng chi nhánh khác | ý nghĩa |
|---|---:|---:|---|
| analyst + `SET LOCAL` branch | 1 864 | 0 | Đường an toàn: chỉ thấy đúng chi nhánh của mình |
| analyst, quên đặt branch | 0 | 0 | Fail-closed: thiếu ngữ cảnh thì 0 dòng, không phải cả bảng |
| pool: request trước `SET` (session), request sau quên | 17 605 | 17 605 | **Rò chéo**: ngữ cảnh chi nhánh 1 của request trước còn bám trên connection |
| view của superuser (`security_invoker=false`) | 180 000 | 178 136 | **Rò toàn bảng**: view chạy bằng quyền owner nên bỏ qua RLS |
| view `security_invoker=true` | 1 864 | 0 | Cách sửa: view chạy bằng quyền người gọi |
| hàm `SECURITY DEFINER` (top-k) | 10 | 8 | **Rò**: hàm chạy bằng quyền owner, trả top-k toàn ngân hàng |
| hàm `SECURITY INVOKER` (top-k) | 2 | 0 | Cách sửa: hàm mặc định INVOKER; chỉ 2 dòng vì post-filter (C1) |
| role `BYPASSRLS` (`etl_job`) | 180 000 | 178 136 | Đúng thiết kế cho ETL, nhưng phải nằm trong danh sách audit |

  Cả 8 phép thử cho kết quả đúng kỳ vọng. Cách sửa và kiểm thử CI cho bốn đường lách:
  1. **Connection pool.** *Sửa:* chỉ đặt ngữ cảnh bằng `set_config('app.branch_id', $1, true)` / `SET LOCAL` trong transaction (chết cùng transaction); pool bật reset (`DISCARD ALL` hoặc `server_reset_query`). *CI:* trên **một** connection, request A đặt chi nhánh X bằng `SET` mức session rồi commit; request B (không đặt) chạy `SELECT count(*) FROM tx_branch` phải trả 0. Thêm bước quét mã nguồn (lint) để chặn mọi `SET app.branch_id` không có `LOCAL`.
  2. **View thường.** *Sửa:* mọi view trên bảng có RLS tạo `WITH (security_invoker = true)`, và owner không phải superuser hay role `BYPASSRLS`. *CI:* `SELECT c.relname FROM pg_class c JOIN pg_depend d ON ... WHERE c.relkind='v' AND NOT coalesce(c.reloptions @> '{security_invoker=true}', false)` cho các view phụ thuộc `tx_branch` phải rỗng; thêm phép thử hành vi: analyst đặt chi nhánh X, đọc view, `count(*) FILTER (WHERE branch_id <> X)` = 0.
  3. **Hàm `SECURITY DEFINER`.** *Sửa:* dùng `SECURITY INVOKER` (mặc định); nếu bắt buộc phải DEFINER thì owner là role thường có RLS, `SET search_path` cố định, và tự lọc `branch_id` theo `current_setting`. *CI:* `SELECT proname FROM pg_proc WHERE prosecdef AND pronamespace = 'public'::regnamespace` phải nằm trong allowlist được duyệt; gọi từng hàm dưới role analyst ở chi nhánh X và khẳng định 0 dòng chi nhánh khác.
  4. **Role `BYPASSRLS` / superuser.** *Sửa:* ứng dụng chạy bằng role thường `NOBYPASSRLS` (superuser luôn bỏ qua RLS kể cả khi `FORCE`); role ETL có `BYPASSRLS` được cấp riêng, gán người chịu trách nhiệm, ghi log. *CI:* `SELECT rolname FROM pg_roles WHERE rolbypassrls OR rolsuper` phải đúng bằng allowlist (ví dụ `postgres`, `etl_job`); ứng dụng tự kiểm khi khởi động rằng `current_user` không có `rolsuper`/`rolbypassrls`, và bảng có `relforcerowsecurity = true`.
- **C5.** Cột `plan` của `qdrant` (`results/branch.csv`): chi nhánh 1 (17 605 điểm khớp) dùng **filtered HNSW**, là xấp xỉ (lọc ngay trong lúc duyệt đồ thị; recall đo được 1,0000 nhưng không có đảm bảo). Chi nhánh 18 (1 864 điểm) và 95 (358 điểm) dùng **payload-index scan (exact)**, vì số điểm khớp dưới `full_scan_threshold` ~2 560 vector (`QD_FULL_SCAN_KB = 100` trong `vlab/txstore.py`). Đây chính là luật ở C2, chỉ khác là Qdrant tự áp dụng theo ước lượng cardinality của payload index: tập khớp nhỏ thì quét chính xác, tập lớn thì đi đồ thị. Hai ngưỡng cũng gần nhau (~2 000 dòng của tôi so với ~2 560 vector). Nhờ lọc *trong* lúc duyệt, Qdrant không bị fill < 1 như post-filter của pgvector.
  - **Qdrant không có RLS**, nên nếu client gửi request thiếu filter `branch_id` thì nhận dữ liệu toàn ngân hàng. Đề xuất: chỉ một **dịch vụ tra cứu nội bộ (gateway)** được giữ API key của Qdrant (mạng chỉ cho gateway gọi tới cổng gRPC). Gateway lấy `branch_id` từ **claim JWT đã ký** của nhân viên, *luôn tự chèn* điều kiện `must: branch_id = claim` vào mọi request, và từ chối mọi filter do client gửi lên có `branch_id` khác. CI thêm phép thử: gọi gateway với filter rỗng hoặc filter chi nhánh khác phải trả 0 dòng lạ. **Cái giá:** thêm một thành phần trên đường nóng (thêm 1 chặng mạng, phải đạt cùng cấp độ an toàn và HA), và an toàn dồn vào code gateway: một bug là rò toàn bộ, không còn lớp phòng thủ ở DB như RLS. Phương án collection riêng mỗi chi nhánh cô lập mạnh hơn (JWT RBAC của Qdrant giới hạn được theo collection), nhưng 100 collection thì tốn RAM và vận hành, chi nhánh nhỏ có index rất nhỏ, và truy vấn liên chi nhánh (hội sở) phải fan-out.

## Phần D: cuộc đua giờ cao điểm

Dòng leaderboard tốt nhất (`results/leaderboard.csv`) và `results/race-2A202603909-pg-hnsw-20261208-001625.json` tương ứng: `team=2A202603909, engine=pg-hnsw, build=m=8,ef_construction=32, params=ef_search=120, qps=1764.3, p99_ms=20.13, recall=0.9426, ghosts=0, write_ratio=0.996, slo_met=True, failed="", score=1764.3` (lượt race 1/3, `results/race-attempts.csv`). Trong json: 0 lỗi, `littles_L` = 16,0, server dùng 3,99/4 lõi, p99 theo từng cửa sổ 5 s nằm trong 18,99–22,26 ms (không có gai do VACUUM hay ghi).

`insert_lag_p99_s`: **0,14** (p50 0,079, max 0,488) · `erasure_lag_p99_s`: **0,113** (p50 0,081, max 0,364) · `write_ratio`: **0,996** (2 995/3 000 insert, 239/240 khách được xoá, 656 dòng)

Năm câu giải thích, mỗi câu dẫn số đo Phần A–C:
1. **Chọn Postgres thay vì Qdrant vì trên máy này đường Qdrant có độ trễ nền ~4,8 ms mỗi truy vấn** (p50 1 client không đổi từ `ef=16` tới 256, `results/sweep.csv`). Ở 16 client nó chỉ đạt 780 QPS và p99 28,12 ms, trượt SLO (`results/churn-qd-int8-20261208-000151.json`), dù insert lag rất tốt (0,10 s).
2. **16 client nằm sau đầu gối 8 client ở A3** (QPS đứng ở ~2 650, CPU 3,8–3,95/4 lõi, `results/ramp.csv`), nên ở 16 client mọi truy vấn xếp hàng chờ CPU. p99 tăng theo chi phí một truy vấn, và ngân sách 25 ms chỉ giữ được khi mỗi truy vấn đủ rẻ. `pg-vchordrq` với `probes` 12–20 cho 1 468–1 659 QPS nhưng p99 25,65–29,04 ms (`results/churn-pg-vchordrq-*.json`) vì mỗi truy vấn đắt hơn HNSW ở cùng recall (B1).
3. **HNSW mặc định (m=16, ef_construction=64) đọc nhanh nhưng trượt luật độ tươi:** dượt ở `ef_search` 40/30/24 cho p99 14–17 ms và 2 495–3 005 QPS, nhưng `insert_lag_p99_s` 6,47 / 8,43 / 3,73 s, dù `write_ratio` 0,98–1,0 (`results/churn-pg-hnsw-20261207-235543.json`, `-235758`, `-20261208-000014`). Mỗi insert HNSW phải chạy một lần tìm kiếm `ef_construction` và cập nhật m hàng xóm, trên 4 lõi đã bão hoà bởi 16 client đọc. Writer đơn luồng tụt lại dần, nên chỉ nhìn `write_ratio` là sai.
4. **Giảm build xuống m=8, ef_construction=32 làm insert rẻ hơn khoảng 4 lần** (ít hàng xóm phải nối, ef nhỏ hơn; build 23,3 s so với 70,4 s ở B1). Insert lag p99 xuống 0,13–0,19 s qua 4 lượt dượt (`results/churn-pg-hnsw-20261208-000929/001142/001303/001426.json`), giữ được ưu điểm đọc rẻ của HNSW trên Postgres. Cái giá là đồ thị thưa hơn, cần `ef_search` lớn hơn cho cùng recall (0,90 ở 60, 0,938 ở 120, B1).
5. **Chọn `ef_search=120` chứ không chọn 60 hay 100 vì biên an toàn:** `ef_search=60` chỉ đạt recall 0,8994 trên tập sống (trượt), 100 cho 0,931 khi sweep, còn 120 cho 0,938–0,943 qua 2 lượt dượt và lượt race. Ở B2 và B3, recall HNSW dao động tới ~0,03 giữa các lần build, và giảng viên build lại trên máy khác, nên cần biên ≥ 0,03 trên ngưỡng 0,90. p99 20,13 ms cũng còn ~5 ms biên dưới 25 ms. Đổi lại, QPS (1 764) thấp hơn cấu hình nhanh nhất khoảng 15–20%.

## Phần E: memo kiến trúc cho hội đồng rủi ro (tối đa 1 trang)

Lựa chọn: **pgvector trong Postgres sẵn có** (HNSW m=8, ef_construction=32; lọc chi nhánh bằng RLS + iterative scan, chi nhánh nhỏ đi exact qua btree).

1. **Số đo** (một máy 4 lõi cho DB; `results/`): trong lượt đua có ghi và xoá đồng thời, p99 = 20,13 ms ≤ 25 ms, **1 764 QPS tại recall 0,9426**, 0 ghost, 0 lỗi (`leaderboard.csv`). catch@1% trên PaySim: exact 0,8915; HNSW m=16 `ef_search=40` 0,868–0,889 qua 3 build (`fraud.csv`). Cấu hình m=8 chưa đo trên PaySim, nên phải đo trước khi go-live. Fill ở chi nhánh 1%: 0,05 với RLS thuần (sai, không có lỗi báo ra), **1,00 với `rls-iterative`** (recall 0,9097, p99 9,27 ms) và 1,00 với exact-btree (p99 2,22 ms) (`branch.csv`). Cần 3 replica như máy này cho 2 000 TPS (A3).
2. **Cô lập chi nhánh:** RLS `FORCE` trên bảng, ứng dụng chạy bằng role `analyst` NOBYPASSRLS, ngữ cảnh đặt bằng `set_config(..., true)` trong transaction; fail-closed khi thiếu ngữ cảnh (0 dòng). Đã kiểm 8 đường (C4): pool session, view owner, `SECURITY DEFINER`, `BYPASSRLS`, mỗi đường có kiểm thử CI. 21/21 dòng `branch.csv` có 0 dòng lạ. **Rủi ro còn lại:** superuser/DBA và role ETL `BYPASSRLS` vẫn đọc toàn bảng (cần audit và quản trị đặc quyền); một view hoặc hàm mới viết sai có thể lọt nếu CI không chạy; và RLS không sửa recall, nên kiểm thử phải gồm cả fill/recall (C1).
3. **Dữ liệu nhạy cảm và quyền xoá:** lịch sử giao dịch là dữ liệu cá nhân nhạy cảm (NĐ 356/2025, Điều 4 khoản 1 điểm k), phải phân quyền hạn chế truy cập và có biện pháp bảo mật (Điều 4 khoản 2). Embedding tính từ giao dịch của một khách được xử lý như dữ liệu cá nhân vì vẫn gắn `customer_id` và giúp xác định khách (Luật 91/2025, Điều 2 khoản 1; dữ liệu đã mã hoá vẫn là dữ liệu cá nhân, Điều 12 khoản 1). Khách có quyền yêu cầu xoá (Luật 91, Điều 4 khoản 1 điểm d; Điều 14 khoản 1). Ngân hàng phản hồi trong 02 ngày làm việc và thực hiện trong 20 ngày (NĐ 356, Điều 5 khoản 4). **Cơ chế:** bảng lineage `customer_id → tx_id`; một câu `DELETE ... WHERE id = ANY(...)` xoá mọi dòng của khách trong một transaction. Đo được `erasure_lag_p99_s` = 0,113 s với 0 ghost, nên **nút thắt là quy trình** (xác minh danh tính, kiểm tra ngoại lệ, duyệt), không phải kỹ thuật. Tuy nhiên `DELETE` chỉ đánh dấu tuple chết: dữ liệu còn trên trang heap và trong index HNSW tới khi VACUUM dọn (lượt đua còn 3 651 dead rows, `race-*.json`), và còn trong WAL và bản sao lưu. Để đáp ứng "xoá bằng biện pháp an toàn, chặn khôi phục trái phép" (Luật 91, Điều 14 khoản 3) cần: VACUUM sau mỗi lô xoá, mã hoá khi lưu, và chính sách hết hạn bản sao lưu ngắn hơn hoặc bằng thời hạn xử lý yêu cầu. **Giữ lại:** khi thuộc ngoại lệ Điều 19 (ví dụ phòng, chống tội phạm, Điều 19 khoản 1 điểm b, hoặc nghĩa vụ lưu theo luật chuyên ngành; Điều 14 khoản 2), vector được chuyển sang bảng cách ly *không nằm trong index tra cứu*, chỉ role điều tra truy cập, có log. Khách được thông báo lý do không xoá (Điều 14 khoản 5). Việc trường hợp nào áp dụng ngoại lệ do pháp chế quyết định.
4. **Vận hành theo TT 09/2020** (cần xác minh văn bản sửa đổi sau 2020): bước tra cứu nằm trong luồng phê duyệt thẻ 24/7 không chấp nhận ngừng ngoài kế hoạch, nên đề xuất **cấp độ 3** (Điều 5 khoản 4 điểm c). Nếu ngân hàng có ≥ 10 triệu khách thì là cấp độ 4 (khoản 5 điểm b), và hệ thống lấy cấp cao nhất của các thành phần (khoản 7). Vector giao dịch là "thông tin cá nhân" (Điều 4 khoản 3); đề xuất ngân hàng xếp thêm vào loại hạn chế tiếp cận (khoản 4), nên **mã hoá khi lưu và khi truyền** (Điều 8 khoản 3) và có phương án chống thất thoát (Điều 8 khoản 4). Sao lưu tự động trong 24 giờ, đưa ra nơi khác chậm nhất ngày làm việc kế tiếp, thử khôi phục hằng năm (Điều 22). Log đăng nhập, cấu hình, truy cập dữ liệu, lỗi và hiệu năng, giữ 3 tháng trực tuyến và 1 năm sao lưu, admin không xoá được log của mình (Điều 26). Tài khoản dịch vụ `analyst`/`etl_job` gán người chịu trách nhiệm, tài khoản quản trị qua máy trung gian, có giới hạn thời gian (Điều 28 khoản 1 điểm c, d). Vì dùng lại Postgres sẵn có, backup, audit, RLS và quy trình đã đạt chuẩn đều dùng lại được. Thêm Qdrant sẽ là **một hệ thống thứ hai** phải làm lại toàn bộ: phân cấp, tài liệu thiết kế an toàn và kiểm thử trước production (Điều 37, 42), sao lưu, log, phân quyền (Qdrant không có RLS, phải xây gateway ở C5), và dự phòng thay thế trong 4 giờ (Điều 49–52).
5. **Rollback:** mọi thay đổi index có kế hoạch khôi phục (TT 09, Điều 41). Index mới build bằng `CREATE INDEX CONCURRENTLY` *song song* với index cũ trên một replica, bật dần (canary) và theo dõi catch@1% và fill. Nếu catch giảm: (a) nút search như `ef_search` đổi tức thì qua cấu hình, trong vài giây; (b) quay về index/replica cũ bằng cách chuyển định tuyến, trong vài phút. Build lại từ đầu mất 23–70 s cho 95K vector trên máy này (B1); ở quy mô thật là hàng giờ, nên **phải giữ index cũ** cho tới khi index mới qua một chu kỳ đo catch.
6. **Giới hạn của bằng chứng:** PaySim là dữ liệu mô phỏng (10 feature, gian lận dễ tụ cụm hơn thực tế); Cohere chỉ là proxy độ khó, không phải giao dịch, và không có nhãn nên không đo được catch cho cấu hình đua. Closed loop đánh giá thấp đuôi độ trễ (client tự chậm lại khi server chậm, gây coordinated omission), trong khi luồng thẻ thật là open loop. 100K vector nằm gọn trong RAM, còn quy mô thật thì không. Riêng máy này: Windows + Docker Desktop, load generator chạy chung host, Qdrant bị đường gRPC làm chậm, cần workaround IPv4, và chỉ một máy đo (không có số của máy giảng viên).

## Ghi chú dùng AI

Công cụ: Claude Code (model Claude Opus 5.5, Anthropic), chạy trong VS Code trên máy đo. Phần AI làm:
- **Chạy lệnh:** clone repo, dựng môi trường, chạy mọi lệnh `lab.py` theo `docs/LAB.md`, gồm dượt `churn` và lượt `race` duy nhất.
- **Gỡ lỗi:** chẩn đoán lỗi kết nối IPv6 (dùng `PGHOSTADDR`), máy tự ngủ, lỗi faiss trên Windows, và độ trễ nền của Qdrant.
- **Chọn cấu hình đua:** đề xuất cấu hình dựa trên các lượt dượt `churn`.


AI không sửa tệp frozen hay tệp nào trong `results/`. Phần pháp lý chỉ dựa trên `docs/LEGAL_NOTES.md`; cấp độ hệ thống, loại thông tin và ngoại lệ giữ lại hồ sơ là đề xuất, cần pháp chế xác nhận. Học viên đã đọc lại báo cáo và đối chiếu các số chính với `results/` trước khi nộp.
