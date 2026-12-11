import type { NextConfig } from "next";

const BACKEND_URL = process.env.RLHF_BACKEND_URL || "http://127.0.0.1:8870";
const isStaticExport = process.env.NEXT_EXPORT === "1";

const nextConfig: NextConfig = isStaticExport
  ? {
      output: "export",
      images: { unoptimized: true },
    }
  : {
      async rewrites() {
        return [
          {
            source: "/api/rlhf/:path*",
            destination: `${BACKEND_URL}/api/rlhf/:path*`,
          },
        ];
      },
    };

export default nextConfig;
