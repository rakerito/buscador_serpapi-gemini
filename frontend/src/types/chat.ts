export type SearchMode =
  | "unspecified"
  | "exact_product"
  | "max_budget"
  | "feature_based";

export type ConversationStatus =
  | "welcome"
  | "awaiting_category"
  | "awaiting_mode"
  | "collecting_preferences"
  | "ready_to_search"
  | "unsupported_category"
  | "completed";

export type QuestionType =
  | "none"
  | "single_choice"
  | "multiple_choice"
  | "free_text"
  | "confirmation";

export type ProductCondition = "new" | "used" | "refurbished" | "unknown";
export type LinkType = "google_shopping" | "direct_store" | "unknown";
export type AvailabilityStatus = "found_in_google_shopping" | "confirmed" | "unknown";
export type MatchType = "exact" | "partial" | "none";
export type ProviderTier = "preferred" | "external" | "unverified";

export interface SuggestedOption {
  id: string;
  label: string;
  value: string;
  description?: string | null;
  search_mode?: SearchMode | null;
}

export interface ProductItem {
  id: string;
  title: string;
  commercial_name?: string | null;
  category: string;
  brand?: string | null;
  model?: string | null;
  variant?: string | null;
  storage_gb?: number | null;
  color?: string | null;
  price?: number | null;
  original_price_text?: string | null;
  currency?: string | null;
  alternative_price?: Record<string, unknown> | null;
  installment?: Record<string, unknown> | null;
  source?: string | null;
  source_icon?: string | null;
  multiple_sources?: boolean;
  provider_tier?: ProviderTier;
  provider_id?: string | null;
  provider_name?: string | null;
  platform_name?: string | null;
  seller_name?: string | null;
  shipper_name?: string | null;
  url?: string | null;
  link_type?: LinkType;
  google_shopping_url?: string | null;
  direct_store_url?: string | null;
  image_url?: string | null;
  additional_images?: string[];
  rating?: number | null;
  reviews?: number | null;
  condition?: ProductCondition;
  condition_raw?: string | null;
  availability_status?: AvailabilityStatus;
  original_product_id?: string | null;
  original_position?: number | null;
  is_suspicious_price?: boolean;
  suspicious_price_reason?: string | null;
  confidence_score?: number;
  quality_flags?: string[];
  verified_specs?: string[];
  match_type?: MatchType;
  matched_criteria?: string[];
  missing_criteria?: string[];
  unverified_criteria?: string[];
  justification?: string | null;
  summary?: string | null;
  technical_specs?: Record<string, string>;
  attributes: Record<string, unknown>;
}

export interface ChatRequestPayload {
  session_id?: string | null;
  message: string;
  category?: string | null;
  search_mode?: SearchMode;
  preferences?: Record<string, unknown>;
  force_search?: boolean;
}

export interface AgentResponse {
  session_id: string;
  category: string | null;
  search_mode: SearchMode;
  status: ConversationStatus;
  message: string;
  current_question?: string | null;
  question_type: QuestionType;
  suggested_options: SuggestedOption[];
  allow_free_text: boolean;
  can_search_now: boolean;
  needs_more_info: boolean;
  needs_clarification: boolean;
  results: ProductItem[];
  collected_preferences: Record<string, unknown>;
  branch_state: Record<string, unknown>;
  search_executed?: boolean;
  search_query?: string | null;
  search_signature?: string | null;
  available_filters?: Array<Record<string, unknown>>;
  match_status?: MatchType | null;
  missing_criteria?: string[];
  unverified_criteria?: string[];
  used_external_fallback?: boolean;
  preferred_results_count?: number;
  external_results_count?: number;
}

export interface ChatMessage {
  id: string;
  sender: "user" | "assistant";
  text: string;
  status?: ConversationStatus;
  searchMode?: SearchMode;
  currentQuestion?: string | null;
  suggestedOptions?: SuggestedOption[];
  results?: ProductItem[];
  searchExecuted?: boolean;
  searchQuery?: string | null;
  matchStatus?: MatchType | null;
  showHelperNote?: boolean;
  canSearchNow?: boolean;
  isError?: boolean;
}
