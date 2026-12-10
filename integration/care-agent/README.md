# Integration audit helpers

Các script trong thư mục này đã được áp dụng vào source FE/BE ngày 09/12/2026. Không cần chạy lại.
Chúng dùng anchor cụ thể, thêm file mới và lưu `.before` để giữ thay đổi có sẵn; không reset Git.
Các bản `.ts/.tsx` ở đây là payload ban đầu trước formatter và cải tiến renderer, không phải business implementation thứ hai.
Source FE/BE đang chạy vẫn thuộc `D:\Project\MedicalCare`; xem danh sách file trong `ai-agent/docs/changed-files.md`.
Nếu chuyển integration sang checkout khác, review diff hiện tại thay vì chạy script trên source đã khác.

Đã thêm gateway `assistant-agent.controller.ts` và test tương ứng; đăng ký controller trong AssistantModule.
Đã thêm CareAgentPanel vào AIAssistantPage; AssistantToolsPanel hiện có dùng `/assistant/agent/chat` cho thao tác
và `/assistant/agent/confirm` sau khi hiển thị dữ liệu chờ xác nhận. Availability preview vẫn dùng API đọc Core cũ.
Đã cập nhật test contract FE và tái sử dụng Result renderer hiện có, không xây lại giao diện.

Core cần cấu hình `CARE_AGENT_ORIGIN` riêng. Không tự sửa `.env` hiện có hoặc restart container.
