-- Streaming multichannel FIR Wiener filter with one time-multiplexed multiply-accumulate.
--
-- Frames of N_CH Q4.12 words arrive one word per accepted cycle (in_valid and in_ready).
-- The sample history lives in one block RAM (address = slot * 32 + ch, slot = frame mod 16).
-- After a full frame, in_ready drops while the MAC walks tap 0..TAPS-1 (tap 0 = newest
-- frame), ch 0..N_CH-1, then the 48-bit sum is rounded half-up, shifted by COEF_FRAC and
-- saturated to 16 bits. Bit-exact model: etnn.wiener.wiener_fixed.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

use work.wiener_coeffs_pkg.all;

entity wiener_fir is
  port (
    clk       : in  std_logic;
    rst       : in  std_logic;  -- synchronous, active high
    in_valid  : in  std_logic;
    in_ready  : out std_logic;
    in_data   : in  signed(15 downto 0);
    out_valid : out std_logic;
    out_data  : out signed(15 downto 0)
  );
end entity;

architecture rtl of wiener_fir is
  constant N_COEF : natural := N_CH * TAPS;

  type ram_t is array (0 to 511) of signed(15 downto 0);
  signal ram : ram_t;

  type state_t is (LOAD, MAC, OUTPUT);
  signal state : state_t := LOAD;

  signal wr_slot : unsigned(3 downto 0) := (others => '0');
  signal wr_ch   : unsigned(4 downto 0) := (others => '0');
  signal newest  : unsigned(3 downto 0) := (others => '0');
  signal warm    : natural range 0 to TAPS := 0;  -- frames received since reset, saturating

  signal k       : natural range 0 to N_COEF - 1 := 0;  -- coefficient index = tap * N_CH + ch
  signal rd_tap  : unsigned(3 downto 0) := (others => '0');
  signal rd_ch   : unsigned(4 downto 0) := (others => '0');
  signal rd_addr : unsigned(8 downto 0);
  signal rd_data : signed(15 downto 0);
  signal coef_q  : signed(17 downto 0);
  signal issuing : std_logic := '0';  -- an address/coefficient pair is issued this cycle
  signal pair_ok : std_logic := '0';  -- rd_data and coef_q hold a valid pair
  signal acc     : signed(47 downto 0) := (others => '0');
begin
  in_ready <= '1' when state = LOAD else '0';
  -- slot of the sample tap frames back; 4-bit subtraction wraps modulo 16
  rd_addr <= (newest - rd_tap) & rd_ch;

  -- Block RAM: one write port (frame loading), one registered read port (one cycle latency).
  ram_p : process(clk)
  begin
    if rising_edge(clk) then
      if in_valid = '1' and state = LOAD then
        ram(to_integer(wr_slot & wr_ch)) <= in_data;
      end if;
      rd_data <= ram(to_integer(rd_addr));
    end if;
  end process;

  ctrl_p : process(clk)
    variable rounded : signed(47 downto 0);
  begin
    if rising_edge(clk) then
      out_valid <= '0';
      if rst = '1' then
        state   <= LOAD;
        wr_slot <= (others => '0');
        wr_ch   <= (others => '0');
        warm    <= 0;
        issuing <= '0';
        pair_ok <= '0';
      else
        case state is
          when LOAD =>
            if in_valid = '1' then
              if wr_ch = N_CH - 1 then
                wr_ch   <= (others => '0');
                newest  <= wr_slot;
                wr_slot <= wr_slot + 1;
                if warm < TAPS then
                  warm <= warm + 1;
                end if;
                k       <= 0;
                rd_tap  <= (others => '0');
                rd_ch   <= (others => '0');
                acc     <= (others => '0');
                issuing <= '1';
                state   <= MAC;
              else
                wr_ch <= wr_ch + 1;
              end if;
            end if;

          when MAC =>
            -- stage 1: the RAM reads rd_addr; latch the matching coefficient alongside
            coef_q  <= COEFS(k);
            pair_ok <= issuing;
            if issuing = '1' then
              if k = N_COEF - 1 then
                issuing <= '0';
              else
                k <= k + 1;
                if rd_ch = N_CH - 1 then
                  rd_ch  <= (others => '0');
                  rd_tap <= rd_tap + 1;
                else
                  rd_ch <= rd_ch + 1;
                end if;
              end if;
            end if;
            -- stage 2: accumulate the pair issued one cycle earlier
            if pair_ok = '1' then
              acc <= acc + resize(rd_data * coef_q, acc'length);
            end if;
            if issuing = '0' and pair_ok = '0' then
              state <= OUTPUT;
            end if;

          when OUTPUT =>
            rounded := shift_right(acc + shift_left(to_signed(1, acc'length), COEF_FRAC - 1), COEF_FRAC);
            if rounded > 32767 then
              out_data <= to_signed(32767, 16);
            elsif rounded < -32768 then
              out_data <= to_signed(-32768, 16);
            else
              out_data <= resize(rounded, 16);
            end if;
            -- warm-up: no output until TAPS frames have filled the history
            if warm = TAPS then
              out_valid <= '1';
            end if;
            state <= LOAD;
        end case;
      end if;
    end if;
  end process;
end architecture;
