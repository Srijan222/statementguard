import type { Metadata, Viewport } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import "./globals.css";

const ibmPlexSans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-ibm-plex-sans",
  display: "swap",
});

const ibmPlexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-ibm-plex-mono",
  display: "swap",
});

const SITE_URL = "https://statementguard.pages.dev";

export const viewport: Viewport = {
  themeColor: "#070b12",
  colorScheme: "dark",
};

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: "StatementGuard — 4-Layer Financial Document Firewall",
    template: "%s | StatementGuard",
  },
  description:
    "Open-source, self-hostable forensic bank statement workbench with PDF structure forensics, ELA + CNN tamper detection, exact Decimal ledger math, domain rules, and LangGraph stip automation. Zero AGPL.",
  applicationName: "StatementGuard",
  keywords: [
    "bank statement forensics",
    "document fraud detection",
    "fintech underwriting",
    "PDF tamper detection",
    "ELA heatmap",
    "LangGraph",
    "open source",
    "Apache-2.0",
  ],
  authors: [{ name: "Srijan", url: "https://github.com/Srijan222/statementguard" }],
  creator: "StatementGuard",
  manifest: "/manifest.webmanifest",
  icons: {
    icon: [
      { url: "/favicon.ico", sizes: "any" },
      { url: "/icon.svg", type: "image/svg+xml" },
    ],
    apple: [{ url: "/apple-touch-icon.png", sizes: "180x180", type: "image/png" }],
  },
  openGraph: {
    type: "website",
    url: SITE_URL,
    siteName: "StatementGuard",
    title: "StatementGuard — 4-Layer Financial Document Firewall",
    description:
      "Detect vector PDF edits, math-consistent photo splices, and missing bank statement pages with exact Decimal math and zero AGPL dependencies.",
    images: [
      {
        url: "/og-image.png",
        width: 1200,
        height: 630,
        alt: "StatementGuard — 4-Layer Financial Document Firewall live underwriting workbench",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "StatementGuard — 4-Layer Financial Document Firewall",
    description:
      "Open-source forensic bank statement workbench: L1 PDF structure, L2 ELA + CNN, L3 Decimal math, L4 domain rules & LangGraph stip chase.",
    images: ["/og-image.png"],
  },
  robots: {
    index: true,
    follow: true,
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${ibmPlexSans.variable} ${ibmPlexMono.variable} dark`}>
      <body className="min-h-screen overflow-hidden antialiased">{children}</body>
    </html>
  );
}
