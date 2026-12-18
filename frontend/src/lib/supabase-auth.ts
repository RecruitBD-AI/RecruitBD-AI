// Lightweight optional Supabase Auth REST helper using ONLY public publishable key.
export const SUPABASE_URL = (import.meta.env?.VITE_SUPABASE_URL?.trim() || "").replace(/\/+$/, "");
export const SUPABASE_KEY = import.meta.env?.VITE_SUPABASE_PUBLISHABLE_KEY?.trim() || "";

export const isSupabaseConfigured = Boolean(SUPABASE_URL && SUPABASE_KEY);

export interface AuthSession {
  accessToken: string;
  email: string;
}

export async function signInWithPassword(email: string, password: string): Promise<AuthSession> {
  if (!isSupabaseConfigured) throw new Error("Supabase auth is not configured.");
  const res = await fetch(`${SUPABASE_URL}/auth/v1/token?grant_type=password`, {
    method: "POST",
    headers: { apikey: SUPABASE_KEY, "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  const body = await res.json().catch(() => null);
  if (!res.ok || !body?.access_token) {
    throw new Error(body?.error_description || body?.msg || "Sign-in failed.");
  }
  return { accessToken: body.access_token, email: body.user?.email || email };
}

export async function signUpWithPassword(
  email: string,
  password: string,
): Promise<AuthSession | null> {
  if (!isSupabaseConfigured) throw new Error("Supabase auth is not configured.");
  const res = await fetch(`${SUPABASE_URL}/auth/v1/signup`, {
    method: "POST",
    headers: { apikey: SUPABASE_KEY, "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(body?.error_description || body?.msg || "Sign-up failed.");
  }
  if (!body?.access_token) return null; // Email confirmation required.
  return { accessToken: body.access_token, email: body.user?.email || email };
}
