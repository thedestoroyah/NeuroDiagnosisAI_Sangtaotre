import { AxiosError } from "axios";
import type { EvaluationSummary } from "@/components/evaluation/types";
import { api } from "@/lib/api";

export const evaluationApi = {
  /** Lấy số liệu bằng phiên hiện tại; cho phép trang báo hết phiên ngay tại chỗ. */
  async getSummary(signal?: AbortSignal): Promise<EvaluationSummary> {
    const response = await api.get<EvaluationSummary>("/evaluation/summary", {
      signal,
      // Trả 401 về trang để người dùng có thể thử lại hoặc đăng nhập lại.
      validateStatus: (status) => status === 401 || (status >= 200 && status < 300),
    });
    if (response.status === 401) {
      throw new AxiosError("Phiên đăng nhập đã hết hạn.", undefined, response.config, undefined, response);
    }
    return response.data;
  },
};
