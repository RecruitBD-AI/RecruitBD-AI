-- RecruitBD-AI Phase 4: Optional user profiles, saved jobs, and application tracker.
-- Follows Supabase RLS & Postgres performance best practices:
--   * RLS enabled on all public tables
--   * Explicit TO authenticated (never deprecated auth.role())
--   * (select auth.uid()) wrapped for initPlan caching
--   * Both USING and WITH CHECK on UPDATE policies
--   * Explicit grants to authenticated, revoked from anon

create extension if not exists pgcrypto;

create or replace function public.set_updated_at()
returns trigger
language plpgsql
security invoker
set search_path = ''
as $$
begin
  new.updated_at = timezone('utc', now());
  return new;
end;
$$;

create table if not exists public.user_profiles (
  user_id uuid primary key references auth.users (id) on delete cascade,
  cv_json jsonb not null default '{}'::jsonb,
  preferences_json jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default timezone('utc', now()),
  updated_at timestamptz not null default timezone('utc', now())
);

create table if not exists public.saved_jobs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  job_id text not null check (char_length(job_id) between 1 and 80),
  job_title text not null check (char_length(job_title) between 1 and 200),
  company text not null default '' check (char_length(company) <= 200),
  location text not null default '' check (char_length(location) <= 200),
  salary_range text not null default '' check (char_length(salary_range) <= 200),
  deadline date,
  match_score real check (match_score is null or (match_score >= 0 and match_score <= 100)),
  status text not null default 'saved'
    check (status in ('saved', 'applied', 'interviewing', 'offer', 'rejected')),
  notes text not null default '' check (char_length(notes) <= 2000),
  created_at timestamptz not null default timezone('utc', now()),
  updated_at timestamptz not null default timezone('utc', now()),
  unique (user_id, job_id)
);

create index if not exists idx_saved_jobs_user_updated
  on public.saved_jobs (user_id, updated_at desc);

create index if not exists idx_saved_jobs_user_status
  on public.saved_jobs (user_id, status);

drop trigger if exists trg_user_profiles_updated_at on public.user_profiles;
create trigger trg_user_profiles_updated_at
  before update on public.user_profiles
  for each row execute function public.set_updated_at();

drop trigger if exists trg_saved_jobs_updated_at on public.saved_jobs;
create trigger trg_saved_jobs_updated_at
  before update on public.saved_jobs
  for each row execute function public.set_updated_at();

alter table public.user_profiles enable row level security;
alter table public.saved_jobs enable row level security;

revoke all on public.user_profiles from anon;
revoke all on public.saved_jobs from anon;
grant select, insert, update, delete on public.user_profiles to authenticated;
grant select, insert, update, delete on public.saved_jobs to authenticated;

drop policy if exists "user_profiles_select_own" on public.user_profiles;
create policy "user_profiles_select_own"
  on public.user_profiles for select
  to authenticated
  using ((select auth.uid()) = user_id);

drop policy if exists "user_profiles_insert_own" on public.user_profiles;
create policy "user_profiles_insert_own"
  on public.user_profiles for insert
  to authenticated
  with check ((select auth.uid()) = user_id);

drop policy if exists "user_profiles_update_own" on public.user_profiles;
create policy "user_profiles_update_own"
  on public.user_profiles for update
  to authenticated
  using ((select auth.uid()) = user_id)
  with check ((select auth.uid()) = user_id);

drop policy if exists "user_profiles_delete_own" on public.user_profiles;
create policy "user_profiles_delete_own"
  on public.user_profiles for delete
  to authenticated
  using ((select auth.uid()) = user_id);

drop policy if exists "saved_jobs_select_own" on public.saved_jobs;
create policy "saved_jobs_select_own"
  on public.saved_jobs for select
  to authenticated
  using ((select auth.uid()) = user_id);

drop policy if exists "saved_jobs_insert_own" on public.saved_jobs;
create policy "saved_jobs_insert_own"
  on public.saved_jobs for insert
  to authenticated
  with check ((select auth.uid()) = user_id);

drop policy if exists "saved_jobs_update_own" on public.saved_jobs;
create policy "saved_jobs_update_own"
  on public.saved_jobs for update
  to authenticated
  using ((select auth.uid()) = user_id)
  with check ((select auth.uid()) = user_id);

drop policy if exists "saved_jobs_delete_own" on public.saved_jobs;
create policy "saved_jobs_delete_own"
  on public.saved_jobs for delete
  to authenticated
  using ((select auth.uid()) = user_id);
