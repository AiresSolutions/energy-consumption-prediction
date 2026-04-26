import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Energy Forecasting Dashboard",
  description: "Bagging-ensemble forecasting on the UCI Household Power dataset",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
